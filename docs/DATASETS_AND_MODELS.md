# CUA datasets & models reference

> Research catalog. Check the exact version and permitted uses of each dataset and model before adoption. See the [evaluation protocol](EVALUATION.md) for training priorities.

OpenSkydive's data strategy follows the complementary recipe recommended for
desktop computer-use agents: **VideoCUA + GroundCUA + NightWatch-Data** covers
*where to click*, *when to click / wait*, and *when to stop*; **AgentNet** and
**ProCUA-SFT** add multi-step planning and large-scale SFT coverage.

| Dataset | Scale | Primary use | License | Hugging Face |
| --- | --- | --- | --- | --- |
| **VideoCUA** | 55 h, 30 FPS recordings, 6M frames, ~10K tasks, 87 apps | Real-time operation & temporal learning (video + millisecond action logs) | MIT | [`ServiceNow/VideoCUA`](https://huggingface.co/datasets/ServiceNow/VideoCUA) |
| **GroundCUA** | 3.56M+ human-verified element annotations, 56K screenshots, 87 apps | Click grounding / UI element localization | MIT | [`ServiceNow/GroundCUA`](https://huggingface.co/datasets/ServiceNow/GroundCUA) |
| **AgentNet** | 22.6K desktop tasks (Win/macOS/Ubuntu), 140+ apps, 190+ websites, avg 18.6 steps | Multi-step operation & task planning with long CoT | MIT | [`xlangai/AgentNet`](https://huggingface.co/datasets/xlangai/AgentNet) |
| **NightWatch-Data** | 16,205 desktop decision points (+7,316 settledness, 50,040 SynthWeb) | Wait / continue / cancel decision points (proactive perception) | Apache-2.0 | [`nullptr04/NightWatch-Data`](https://huggingface.co/datasets/nullptr04/NightWatch-Data) |
| **ProCUA-SFT** | 93,566 trajectories ≈ 3.1M step-prefix samples, 2,484 app combinations | Large-scale supervised fine-tuning | CC BY 4.0 | [`nvidia/ProCUA-SFT`](https://huggingface.co/datasets/nvidia/ProCUA-SFT) |

Recommended combination: **VideoCUA + GroundCUA + NightWatch-Data** — the first
provides real interaction videos and temporal action supervision, the second
provides dense pixel-precise click targets, and the third supervises whether an
agent should **wait**, **continue**, or **cancel** (stop/re-plan) at a screen
checkpoint.

---

## Associated models

| Model | Base | Data | Role | License / link |
| --- | --- | --- | --- | --- |
| **GroundNext-7B-V0** | Qwen2.5-VL-7B-Instruct | 700K GroundCUA SFT samples (SFT + RLOO RL) | GUI element grounding: 52.9% ScreenSpot-Pro, 67.7% OSWorld-G, 60.3% UI-Vision (desktop avg), 50.6% OSWorld with a reasoning model | Apache-2.0 · [`ServiceNow/GroundNext-7B-V0`](https://huggingface.co/ServiceNow/GroundNext-7B-V0) |
| **GroundNext-3B** | — | GroundCUA | Smaller grounding model reported in the GroundCUA paper (49.8% ScreenSpot-Pro, 64.2% OSWorld-G, desktop avg 58.7%). The public ServiceNow HF author page currently hosts the 7B checkpoint. | arXiv:2511.07332 |
| **NightWatch-0.8B** | vllm-sr/d3-lite (Decision 3.0, 0.85B, on Qwen3.5-0.8B) | NightWatch-Data | Fast watcher: answers a fixed question bank with probabilities from one encoding (*settled*, *still_changing*, *loading*, *dialog*, *error*, *unexpected*, *effect*, *target_present*, *target_changed*, …); no text generation. Fits OpenSkydive's 0.5–1B fast visual-model slot. | Apache-2.0 · [`nullptr04/NightWatch-0.8B`](https://huggingface.co/nullptr04/NightWatch-0.8B) |
| **OpenCUA-7B / 32B / 72B** | Qwen2.5-VL / others | AgentNet + OpenCUA data | End-to-end computer-use agents trained with AgentNet trajectories and CoT levels L1–L3 (Action+Code, +Thought, +Observation); OpenCUA-32B reaches ~45% OSWorld-Verified at 100 steps | [`xlangai/OpenCUA-7B`](https://huggingface.co/xlangai/OpenCUA-7B), [`xlangai/OpenCUA-32B`](https://huggingface.co/xlangai/OpenCUA-32B), [`xlangai/OpenCUA-72B`](https://huggingface.co/xlangai/OpenCUA-72B) |
| **ProCUA-SFT (UI-TARS-7B result)** | UI-TARS-7B | ProCUA-SFT | Technical report: 1 epoch SFT on ProCUA-SFT reaches **45.0% on OSWorld** (+18.7 pp over base UI-TARS-7B); the report notes the AgentNet-only baseline shows negative transfer (26.3% → 8–10%), motivating high-quality mixed SFT data. | arXiv:2606.17321 · [`nvidia/ProCUA-SFT`](https://huggingface.co/datasets/nvidia/ProCUA-SFT) |
| **Qwen2.5-Omni-3B / 7B (OpenSkydive students)** | Qwen2.5-Omni | VideoCUA + virtual desktop (+ optional GroundCUA/AgentNet/ProCUA) | Omni-VLA policy trained in this repo with LoRA (3B) / 4-bit QLoRA (7B QLoRA = ~11B total), streaming action JSON/chunks, temporal two-frame context, optional audio instruction | See [OMNI_TRAINING.md](OMNI_TRAINING.md) |

---

## How the pieces fit OpenSkydive's Streaming Video-to-Action architecture

```
Desktop Capture (1-30 FPS)
  -> ScreenDiffDetector: tile diff + local regions + keyframes
  -> 0.5-1B fast watcher slot
       NightWatch-0.8B / any FastUICheckHook returns {"watcher": probabilities}
       -> openskydive.streaming.watcher_decision -> wait | continue | cancel
          (wait=keep streaming, continue+wake=dispatch next action,
           cancel+interrupt=stale screen / dialog, cancel+void=target moved or gone)
  -> 4-11B streaming vision-action policy
       Qwen2.5-Omni-3B LoRA / Qwen2.5-Omni-7B QLoRA (VideoCUA + virtual mix)
       optional GroundNext-7B grounding for precise click coordinates
  -> TwoTierSafety + AgentEngine -> VirtualRuntime / RealRuntime (mouse/keyboard)
```

### Watcher decision policy (`openskydive/streaming.py`)

`watcher_decision(probs, analysis=..., policy=WatcherPolicy())` accepts
NightWatch question probabilities as booleans, scalars, dicts, or binary soft
labels `[P(no), P(yes)]` and returns `{decision, intervention, reason, signals}`:

| Watcher signal | Decision | Intervention |
| --- | --- | --- |
| `target_present` low, or `target_changed` / `target_moved` / `target_occluded` high | `cancel` | `void` (discard stale pending action, re-plan) |
| `dialog` / `error` / `unexpected` high | `cancel` | `interrupt` (restart reasoning from a fresh frame) |
| `still_changing` / `loading` / `long_operation` high, or `settled` low | `wait` | `wait` |
| `settled` high | `continue` | `wake` (screen ready; wake immediately) |
| no watcher verdict | uses `FrameAnalysis.ui_ready` heuristic | `wake` / `wait` |

A `FastUICheckHook` may return `{"ui_ready": bool, "ui_state": str, "reason": str,
"watcher": {question: probability}}`; `apply_fast_ui_hook` updates
`FrameAnalysis.ui_ready` / `ui_state` and stores the derived `decision` in
`FrameAnalysis.decision` (included in `/api/status` and WS frame payloads).

### Dataset importers

All importers write reproducible dataset directories with `meta.json` (source,
license, citation, counts, config). Trajectory/grounding outputs use the standard
`train.jsonl` / `eval.jsonl` schema and validate with
`python training/check_dataset.py <dir>`.

```bash
# VideoCUA (already integrated; committed 4-app sample)
python training/import_videocua.py --fetch-apps "OnlyOffice Forms,GrassGIS,PDFedit,KDevelop" \
  --work-dir training/data/videocua_raw --out training/data/videocua_sample --chunks

# GroundCUA: annotation JSON + images -> click grounding records (bbox center)
python training/import_groundcua.py \
  --raw-dir training/data/groundcua_raw \
  --out training/data/groundcua_sample \
  --platforms Blender,GIMP,Inkscape --max-images 60 --max-elements-per-image 8
python training/check_dataset.py training/data/groundcua_sample

# NightWatch-Data: extract tar shards, derive wait/continue/cancel decisions
python training/import_nightwatch.py --extract-images \
  --raw-dir training/data/nightwatch_raw/desktop \
  --out training/data/nightwatch_sample \
  --copy-images --max-train 400 --max-eval 120

# AgentNet: JSONL trajectories + extracted images (normalized PyAutoGUI coords)
python training/import_agent_trajectories.py --format agentnet \
  --jsonl training/data/agentnet_raw/agentnet_win_mac_18k.jsonl \
  --image-dir training/data/agentnet_raw/win_mac_images \
  --out training/data/agentnet_sample --max-tasks 40 --chunks
python training/check_dataset.py training/data/agentnet_sample

# ProCUA-SFT: extracted part_*/.../trajectory.json + PNG screenshots
python training/import_agent_trajectories.py --format procua \
  --raw-dir training/data/procua_raw \
  --out training/data/procua_sample --max-tasks 40 --chunks
python training/check_dataset.py training/data/procua_sample
```

Importer details:

- **VideoCUA** (`import_videocua.py`): per-app ZIP download, OpenCV frame
  sampling 0.1 s before each executable action, scroll sign inverted, drag
  pairing, hover/`MOVE_TO` noise skipped, 2-action chunks and `prev_image`.
  Committed sample: 4 apps, 59 tasks, 245 train / 54 eval records.
- **GroundCUA** (`import_groundcua.py`): each annotation file is paired with its
  screenshot (resized JPEG ≤1280 px), selects up to N high-priority elements per
  screenshot (prefer text + category, deterministic seed-based tie break), emits
  instruction templates such as `Click the button labeled "Save".`, bbox center
  scaled into `action {"type":"click","x":...,"y":...,"label":...}`, keeps
  scaled `bbox` for grounding-dedicated training, and uses task-level splits.
- **NightWatch-Data** (`import_nightwatch.py`): streams `examples*.jsonl`,
  optionally extracts `images-*.tar` safely (path traversal rejected), optionally
  copies/resizes up to 4 images per example, preserves `questions`, `labels`,
  `soft`, `label_source`, and computes explicit `decision` + `intervention` via
  `watcher_decision`. Output is watcher-training format
  (`target_kind: "decision"`), not action SFT.
- **AgentNet** (`import_agent_trajectories.py --format agentnet`): filters
  redundant steps/alignment scores, maps PyAutoGUI calls
  (`click`/`rightClick`/`doubleClick`/`dragTo`/`scroll`/`write`/`press`/`hotkey`/
  `sleep`) to OpenSkydive actions, converts normalized 0–1 coordinates to the
  resized frame, adds thought/message/history, optional `prev_image` and chunks.
- **ProCUA-SFT** (`import_agent_trajectories.py --format procua`): walks
  extracted `trajectory.json` files, resolves screenshot paths relative to the
  restored root, maps `pyautogui_command` (auto pixel/normalized detection),
  keeps subgoal/thought as history/thought, task-level split hashing.

### Current status in this repo

- **Implemented and tested locally** (synthetic fixtures + VideoCUA real sample):
  all four importers, `watcher_decision`, `apply_fast_ui_hook`, dataset checker,
  and `tests/test_import_cua_extra.py` / `tests/test_streaming.py`.
- **Committed datasets**: `training/data/videocua_sample` (~13 MB),
  `training/data/distilled_astra_sample` (15 verified GPT-6.3-Astra teacher
  labels) and `training/data/synthetic_ui_sample` (150 self-built multi-scenario
  UI records, 5 MB). The full GroundCUA / NightWatch / AgentNet / ProCUA
  repositories are tens to hundreds of GB, so they are not vendored; run the
  importers above on extracted data.
- **Models referenced, not downloaded/trained locally**: GroundNext-7B-V0,
  NightWatch-0.8B, OpenCUA-7B/32B/72B and the ProCUA-SFT UI-TARS-7B result.
  OpenSkydive's trained students are Qwen2.5-Omni-3B LoRA and Qwen2.5-Omni-7B
  4-bit QLoRA; GroundNext and NightWatch can be plugged in as grounding tool and
  fast watcher hook respectively.

### Additional open datasets (HF metadata verified 2026-12-15)

These complement the five core sources. Repository sizes/licenses come from the
Hugging Face API; always re-check each dataset card before use.

| Dataset | HF repo | License | Contents / access | OpenSkydive use |
| --- | --- | --- | --- | --- |
| **ScreenSpot-v2** | [`OS-Copilot/ScreenSpot-v2`](https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2) | Apache-2.0 | desktop (334 rows) / mobile / web JSON annotations + `screenspotv2_image.zip` 1.33 GB | Desktop/web/mobile click grounding; convert with `training/import_screenspot.py` |
| **ScreenSpot-Pro** | [`likaixin/ScreenSpot-Pro`](https://huggingface.co/datasets/likaixin/ScreenSpot-Pro) | MIT | 1K–10K high-resolution professional desktop grounding | Hard grounding eval / fine-tune at higher resolution |
| **UI-Vision** | [`ServiceNow/ui-vision`](https://huggingface.co/datasets/ServiceNow/ui-vision) | MIT | `annotations/`, `assets/`, `images/` directories; desktop GUI perception & interaction benchmark | Desktop grounding/eval complementing GroundCUA |
| **OSWorld v2 tasks** | [`xlangai/osworld_v2_tasks`](https://huggingface.co/datasets/xlangai/osworld_v2_tasks) | Apache-2.0 | gated (auto); 110 `task_*.py` (~3.3 MB) task definitions | Verifiable desktop task definitions for eval/RL (bring your own VM/screenshots) |
| **GUI-Odyssey** | [`OpenGVLab/GUI-Odyssey`](https://huggingface.co/datasets/OpenGVLab/GUI-Odyssey) | CC-BY-4.0 | `all_anno.json` 33.7 MB + images; cross-platform GUI navigation trajectories | Cross-app navigation / action trajectories (adapter via `import_public_dataset.py`) |
| **OmniAct** | [`Writer/omniact`](https://huggingface.co/datasets/Writer/omniact) | MIT | train 6,788 / test 2,020; `annotation.zip` + `combined.json` 3.8 MB + images (~418 MB) | Desktop + web action/grounding data |
| **Mind2Web** | [`osunlp/Mind2Web`](https://huggingface.co/datasets/osunlp/Mind2Web) | CC-BY-4.0 | `scores_all_data.pkl` 245 MB + `test.zip` 568 MB | Web-agent trajectory/action modeling |
| **WaveUI-25k** | [`agentsea/wave-ui-25k`](https://huggingface.co/datasets/agentsea/wave-ui-25k) | card omits license | 25k labeled UI elements (parquet, 10K–100K size) | UI element grounding (check source/license first) |
| **WebUI-7k** | [`biglab/webui-7k`](https://huggingface.co/datasets/biglab/webui-7k) | other (WebUI project) | ~8.4 GB split zip + JSON | Web UI action prediction |
| **AITW** | [`cjfcsjt/AITW_General`](https://huggingface.co/datasets/cjfcsjt/AITW_General) | card omits license | 100K–1M mobile Android GUI trajectories (parquet) | Mobile GUI trajectory coverage (check original AITW terms) |

```bash
# ScreenSpot v2 -> click-grounding records (dirs and/or zip for --images)
python training/import_screenspot.py \
  --annotations screenspot_desktop_v2.json screenspot_web_v2.json screenspot_mobile_v2.json \
  --images screenspotv2_image.zip \
  --out training/data/screenspot_sample --max-records 200
python training/check_dataset.py training/data/screenspot_sample
```

Notes:
- ScreenSpot-v2 annotations are JSON lists of `{img_filename, bbox: [x, y, w, h],
  instruction, data_type, data_source}`; the importer resizes images to ≤1280 px,
  scales bboxes/click coordinates, dedupes images and splits by `task_id` hash.
- OSWorld v2 tasks are gated (`gated: auto`) and contain Python task classes,
  not screenshots; pair them with your own desktop/VM capture or the verifiable
  RL environment in `training/rl_env.py`.
- WaveUI-25k / AITW / WebUI-7k cards leave the license unspecified/"other";
  check the original dataset/project terms before mixing them.

### Self-built synthetic multi-scenario UI dataset

[`training/generate_synthetic_ui_dataset.py`](../training/generate_synthetic_ui_dataset.py)
renders a deterministic Pillow desktop SFT dataset covering **13 scenarios**
(settings, dialog, file_dialog, table, code_editor, browser, calendar, mail,
photo_editor, media_player, terminal, wizard, maps), **4 themes**, **6
resolutions** and EN/ZH instructions, with click/type/key/drag/done labels,
optional 2-action chunks and `prev_image`. Local full v1: **450 train / 150 eval**
records, 342 frames (23 MB); committed sample:
`training/data/synthetic_ui_sample` (95 train / 55 eval, 5 MB). Both pass
`check_dataset` and `build_mix` quality gates. Details and extension notes:
[SYNTHETIC_UI_DATASET.md](SYNTHETIC_UI_DATASET.md).

### v3 curated mixtures and post-training pipeline

- **Weighted mixer**: `training/build_mix.py` + recipes under
  `training/mix_recipes/`. Recommended 100K-step reference ratio: 40%
  open-source real trajectories (VideoCUA 18% + AgentNet 14% + ProCUA-SFT 8%),
  15% GroundCUA grounding, 15% real desktop self-collected 4K/1080p/DPI data,
  20% verified strong-teacher distillation, 10% synthetic/format coverage.
- **Stage 0 mid-training**: `v3_midtrain_3b.json` grounding-heavy mixture.
- **Stage 1 SFT**: `v3_l2_3b_pilot.json` (30K) → `v3_l2_3b_scale.json` (100K)
  for compact L2; `v3_7b_qlora.json` (60K) for the 7B accuracy path.
- **Stage 2 post-training**: verifiable RL environment `training/rl_env.py`,
  rollout/preference collector `training/collect_rollouts.py`, reward-weighted
  RFT via `train_lora.py --stage rft --reward-weighting`, DeepSeek-style online
  GRPO via `training/train_grpo.py`, and teacher voting via
  `distill_teacher.py --votes`.
- Full staged commands, parity rules and evaluation gates:
  [TRAINING_PLAN.md](TRAINING_PLAN.md).

### Licenses & attribution

- **VideoCUA** — MIT; CUA-Suite / arXiv:2603.24440. Cite CUA-Suite when publishing results.
- **GroundCUA** — MIT; arXiv:2511.07332 (Feizi et al., *Grounding Computer Use Agents on Human Demonstrations*, ICLR 2026).
- **AgentNet / OpenCUA** — MIT; arXiv:2508.09123 (Wang et al., *OpenCUA: Open Foundations for Computer-Use Agents*).
- **NightWatch-Data / NightWatch-0.8B** — Apache-2.0; arXiv:2611.28947 (*Don't Sleep, Keep Watch: Proactive Perception for Computer-Use Agents*).
- **ProCUA-SFT** — CC BY 4.0; arXiv:2606.17321 (*ProCUA-SFT Technical Report*, NVIDIA). Respect attribution requirements (including Zenodo10K presentation inputs).
