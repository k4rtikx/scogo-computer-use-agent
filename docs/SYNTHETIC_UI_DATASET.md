# Synthetic multi-scenario UI dataset (`synthetic_ui_v1`)

> Synthetic data guide. [Evaluate](EVALUATION.md) synthetic samples separately from tasks in real applications.

`training/generate_synthetic_ui_dataset.py` self-builds a deterministic desktop
computer-use SFT dataset beyond the fixed 5-app virtual demo desktop. It renders
realistic Pillow desktop scenes, computes widget bounding boxes, and emits
expert trajectories with `click` / `type` / `key` / `drag` / `done` actions in
the standard OpenSkydive JSONL schema (`train.jsonl`, `eval.jsonl`, `images/`,
`meta.json`).

## Scenarios (13)

| Scenario | App / flow | Example tasks | Actions |
| --- | --- | --- | --- |
| `settings` | Preferences with sidebar, toggles, language dropdown | toggle "Sound effects", change language to Deutsch, save changes | click, done |
| `dialog` | Confirm/cancel modal over a dimmed app | dismiss "Delete 3 items?" with Cancel; tick "Don't ask again" + confirm | click, done |
| `file_dialog` | Open File / Save As dialog | open `quarterly_report.pdf`; save as `summary_v2.md` | click, type, done |
| `table` | Invoice data table with search, sortable headers, row actions | sort by Owner; open row `INV-2041`; search "Paid" | click, type, key, done |
| `code_editor` | IDE with explorer, tabs, syntax-styled code, terminal | open `utils.py` and click Run; switch tab | click, done |
| `browser` | Browser with tabs, address bar, page links and search | click "Pricing" link; search the docs | click, type, done |
| `calendar` | Month grid with agenda sidebar | select March 14; next month + select date; create new event | click, done |
| `mail` | Mail client with folders, toolbar, message list, reading pane | open an email; reply to Maya Chen and send; star an email | click, type, done |
| `photo_editor` | Tool palette, photo canvas, sliders, Export | select Crop; click Export; Brush + drag stroke on canvas | click, drag, done |
| `media_player` | Playlist, album art, transport controls, volume | Play/Pause; Next track; play a playlist item | click, done |
| `terminal` | Tabs (bash/python/logs) + terminal prompt | run `git status`; switch to the `python` tab | click, type, key, done |
| `wizard` | 3-step setup wizard with option cards, checkbox, Back/Next | choose "Work" + Next; accept terms + Next; Back | click, done |
| `maps` | Saved places sidebar, stylised map, pins, zoom, Directions | click a map pin; zoom in; get directions | click, done |

## Composition

The generated style varies per trajectory:

- **4 themes**: `dark`, `light`, `ocean`, `warm` (Pillow palette tokens)
- **6 resolutions**: 1280×800, 1280×720, 1366×768, 1440×900, 1600×900, 1024×768
  (layout and fonts scale with the viewport; coordinates are in native pixels)
- **Languages**: English and Chinese task instructions (UI chrome stays English)
- **Deterministic jitter**: click coordinates are sampled inside the widget
  bounding box (not always the exact center)
- **Optional `--chunks`**: 2-action VLA chunk records (`target_kind: "chunk"`)
- **Optional `--prev-frame`**: previous observation `prev_image` for step > 1
- **Task-level split**: held-out trajectories are disjoint by `task_id`

## Full v1 dataset (local)

Generated with:

```bash
python training/generate_synthetic_ui_dataset.py \
  --out <DIR>/synthetic_ui_v1 \
  --variants 2 --langs en,zh --chunks --prev-frame --seed 2026
```

| Metric | Value |
| --- | ---: |
| Trajectories | 144 (13 scenarios × templates × 2 variants × EN/ZH) |
| Train / eval records | **450 / 150** (includes 228 chunk records) |
| Unique frames | 342 (JPEG, 22.3 MB) |
| Total size | ~23 MB |
| Action types (single) | click 196, done 144, type 20, key 8, drag 4 |
| Themes | dark 34, light 34, ocean 38, warm 38 trajectories |
| Resolutions | six widths, 22–25 trajectories each |
| Validation | `training/check_dataset.py` passes; `build_mix.py` smoke passes |

Full data location on the build machine:
`<TEMP>\openskydive_v3\data\synthetic_ui_v1`
(summary also in `training/results/synthetic_ui_v1_summary.json`).

## Committed sample

`training/data/synthetic_ui_sample/` is a compact reproducible subset committed
to the repo (95 train / 55 eval, 79 images, 5.0 MB):
`--variants 1 --langs en --themes dark --resolutions 1280x800 --chunks --prev-frame --seed 7`.
It covers all 13 scenarios and is included in CI's `check_dataset` step.

## Using it for training

Point a `build_mix.py` recipe source at either the full directory or the sample:

```json
{
  "name": "synthetic_ui",
  "dir": "training/data/synthetic_ui_sample",
  "weight": 0.1
}
```

The `synthetic_ui` source passes the standard quality gates (screen size matches
image, click labels present, coordinates in bounds, no task-id overlap with
eval, chunk/prev-frame records accepted). Mix it at a minority weight (≈5–10%)
alongside real trajectories (VideoCUA / GroundCUA / own desktop captures) and
teacher-distilled data so synthetic layout coverage complements real-app data
without dominating it.

## Limitations

- Rendered UI scenes are cleaner and more regular than real desktop apps; they
  teach layout/control vocabulary and multi-step action formats, not the visual
  noise of real screenshots.
- Some single-step sequences are deterministic by construction; long-horizon
  planning over 6+ steps is not covered here (use `training/rl_env.py` or
  real trajectories).
- `drag` has limited coverage (photo editor brush); expand
  `gen_photo_brush` or add scenarios for richer continuous control.
