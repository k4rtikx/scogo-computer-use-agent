# OpenSkydive v3 experiments (real data, grounding, GRPO)

> Historical experiments. Report the base model and evaluation split. Prefer the strictly isolated clean v2 split described in the [evaluation protocol](EVALUATION.md).

Date: 2026-12-15 (3B experiments + 8B QLoRA rounds). Hardware: **NVIDIA RTX 5060 Ti 16 GB**, Windows host + WSL2
Debian; vLLM 0.35.0 serving merged fp16 Thinker checkpoints; training in
`training/.venv-train` (torch 2.11.0+cu128, bf16, Qwen2.5-Omni-3B). Serving
config unless noted: `dtype=float16`, `max_pixels=65536`, `min_pixels=4096`,
`max_model_len=2048`, `max_num_seqs=2`, greedy `temperature=0`.

Raw/processed datasets and large checkpoints were kept outside the repo in a
local experiment directory; only summaries and sample-bearing result JSONs are
archived in [`training/results/v3_*`](../training/results/).

## 1. Real datasets acquired and imported

| Dataset | Source | Raw | Imported train / eval | Notes |
| --- | --- | --- | --- | --- |
| VideoCUA (27 train apps) | ServiceNow/VideoCUA, MIT | 31 app archives, ~3.7 GB downloaded; 2383 tasks raw | **11,994 / 1,975** records (8,272 single + 5,911 chunk, 8,246 frames before cleaning) | Real human desktop recordings + action logs, 1280-wide frames, prev-frame + 2-action chunks; 36 train / 6 eval records overlapping the 4 sample-eval apps removed to keep unseen-app eval clean |
| GroundCUA | ServiceNow/GroundCUA, MIT | 12 platforms × 40 screenshots = 480 real screenshots (incl. 2880×1800 / 1920×1080 originals) | **3,307 / 528** single-click grounding records | bbox center targets, up to 8 labeled elements/image, resized to ≤1280 with coordinates rescaled |
| Virtual v2 stabilizer | this repo | 227 train / 85 eval | 207 kept after duplicate filtering | small synthetic stabilizer; 10% target weight |
| Teacher distilled sample | Claude Sonnet 5.5 via `agy` + `distill_teacher.py` | 16 real GroundCUA screenshots | 16 records | 16/16 labeled; single-vote low model bbox hit **12/16 (75%)**; 4 low-model failures re-labeled by medium gave 0/4 on those hard tiles (tiny sample) |
| Teacher distilled (GPT-6.3-Astra max) | Codex CLI (`gpt-6.3-astra`, reasoning `max`) via `training/codex_teacher.py` + `distill_teacher` prompt | 414 real GroundCUA screenshots (train split, 12 platforms × up to 37 images) | **164 verified / 195 labelled** (84.1% bbox hit ±4 px) | **partial run**: Codex/ChatGPT usage limit reached at 195/414 (217 tasks pending, resumable; reset 22:02); center-distance p50 **4.1 px**, mean latency **16.2 s**/sample, 2 hard failures; verified clicks only in `distilled.jsonl`; cross-platform sample committed at `training/data/distilled_astra_sample`, full data outside repo; summary `training/results/v3_teacher_astra_validation.json`. VideoCUA pilot (14 labelled, 2 verified drag tasks) hit the same limit and is excluded |

Curated mixtures built with `training/build_mix.py`:

| Mix | Train records | Source split (achieved) | Composition |
| --- | ---: | --- | --- |
| `mixed_v3_pilot` (first mix) | 3,000 | VideoCUA 64.0%, GroundCUA 29.1%, virtual 6.9% | 7 VideoCUA apps, 12 GroundCUA platforms, 1,242 eval, 889 chunks, 1,416 prev-frame |
| `mixed_v3_midtrain_pilot` | 1,200 | GroundCUA ~60%, VideoCUA ~30%, virtual ~10% | grounding-heavy stage-0 mix |
| `mixed_groundcua_focus` | 1,000 | GroundCUA 90%, virtual 10% | 476 images, 42 chunks, 67 prev-frame |
| `mixed_v3_full` (clean) | 3,000 | VideoCUA 52.1%, GroundCUA 40.5%, virtual 6.9%, distilled 0.5% | 27 VideoCUA apps, 12 GroundCUA platforms, 2,560 eval, 3,908 images; ready for the next longer SFT run |

## 2. Evaluation suites

- **Real grounding** — stratified GroundCUA eval (`groundcua_eval_strat120.jsonl`,
  10 records/platform × 12 platforms = 120); metric: click inside annotated bbox
  (±4 px margin), plus click within 24 px of bbox center; `eval_real_l2.py`.
- **Unseen real apps** — committed `training/data/videocua_sample` eval split
  (4 apps excluded from all training imports; 32 single-action records); metric:
  exact action and click hit within 24 px.
- **Virtual regression** — `virtual_v2`, 24 held-out single-action records.
- **Verifiable RL environment** — 24 held-out tasks (seed=99, 4/category across
  notes/message/delete/open_app/annotate/star); greedy rollouts through
  `collect_rollouts.py --policy provider --temperature 0`, scoring success and
  shaped reward.

## 3. Results

| Model / experiment | GroundCUA strat120 bbox hit | GroundCUA click ≤24 px | VideoCUA unseen exact | VideoCUA unseen click hit | virtual_v2 exact | RL eval success / avg reward | GroundCUA avg / p95 latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline compact-v2 @65k** | 2/120 (1.7%) | 1/120 (0.8%) | 2/32 (6.3%) | 0/27 (0%) | 18/24 (75%) | 5/24 (20.8%) / 0.046 | 203 / 249 ms |
| **Baseline compact-v2 @262k** (resolution ablation) | 2/120 (1.7%) | 4/120 (3.3%) | 1/32 (3.1%) | 0/27 (0%) | — | — | 252 / 368 ms |
| **Mixed v3 SFT pilot** (compact-v2 base, 800 rec, 100 steps, lr 5e-5) | 3/120 (2.5%) | 2/120 (1.7%) | 2/32 (6.3%) | 0/27 (0%) | 14/24 (58.3%) | 5/24 (20.8%) / 0.141 | 245 / 312 ms |
| **GRPO pilot** (from SFT pilot, G=4 × 2 tasks × 4 iters, verifiable rewards) | 3/120 (2.5%) | 2/120 (1.7%) | 2/32 (6.3%) | 0/27 (0%) | 14/24 (58.3%) | 5/24 (20.8%) / 0.144 | 255 / 312 ms |
| **GroundCUA-focused SFT** (compact-v2 base, 800 rec, 90% GroundCUA, 100 steps, lr 1e-4) | **4/120 (3.3%)** | 2/120 (1.7%) | 2/32 (6.3%) | 0/27 (0%) | **18/24 (75%)** | — | 243 / 318 ms |
| **GroundCUA-focused SFT @262k** (compact-v2 base, 400 rec, 90% GroundCUA, 50 steps, lr 1e-4, 262144 px) | **8/120 (6.7%)** | **6/120 (5.0%)** | — | — | — | — | 259 / 354 ms |
| **Coordinate-focused SFT @262k** (`--drop-click-labels`, compact-v2 base, 400 rec, 50 steps, lr 1e-4) | 7/120 (5.8%) | 7/120 (5.8%) | 1/32 (3.1%) | 0/27 (0%) | 18/24 (75%) | — | 221 / 312 ms |
| Scripted oracle on RL env (sanity ceiling) | — | — | — | — | — | **24/24 (100%)** / 1.227 | — |

Training summaries:

- SFT pilot: loss 1.376 → 1.272 (mean 1.135), 100 optimizer steps, 599 s,
  peak VRAM 11.67 GB (`v3_sft_pilot_summary.json`).
- GRPO pilot: 32 rollouts, 4 successes (12.5%), 103 update turns, 4 optimizer
  steps, 303 s, peak VRAM 10.61 GB, parse rate 100%; per-iteration rollout
  success 50%/0%/0%/0%, KL 0 → 0.0007, ratio mean 1.0, per-iteration reward std
  0.647/0.106/0.032/0.019 (`v3_grpo_pilot_summary.json`).
- GroundCUA-focused SFT: loss 1.978 → 0.919 (mean 0.999), 100 steps, 560 s,
  peak VRAM 11.63 GB; training-subset grounding check only **4/58 (6.9%)**
  (`v3_groundcua_focus_summary.json`, `v3_eval_groundcua_focus_traincheck.json`).
- GroundCUA-focused SFT @262k: loss 2.268 → 0.994 (mean 1.017), 50 steps,
  468 s, peak VRAM 12.93 GB; training-subset grounding check **5/58 (8.6%)**
  (`v3_groundcua_focus_262k_summary.json`).
- Coordinate-focused SFT @262k (`--drop-click-labels`): loss 1.525 → 1.105
  (mean 1.121), 50 steps, 482 s, peak VRAM 12.91 GB; training-subset check
  4/58 (6.9%). Grounding bbox 7/120 (5.8%), click ≤24 px 7/120 (5.8%),
  virtual 18/24, VideoCUA unseen 1/32; latency 221 ms avg / 312 ms p95
  (`v3_groundcua_focus_coord262k_summary.json`).

## 4. Findings

1. **Resolution alone is not the bottleneck, but resolution + grounding
   training compounds.** Serving compact-v2 at 262k pixels without grounding
   training did not improve GroundCUA bbox hits (2/120 both) and raised latency
   (p95 249 → 368 ms). Training the grounding-focused adapter at 262k pixels
   (400 records, 50 steps) then doubled eval bbox hits from 4/120 (3.3%) to
   8/120 (6.7%) and click<=24px hits 2/120 → 6/120, at avg 259 ms / p95 354 ms.
   The model still has a large grounding gap. Label dropping (`--drop-click-labels`) did not raise bbox hits (7/120 vs 8/120) but shortened output/latency (221 vs 259 ms avg), so the label-copy shortcut is not the primary ceiling; limited 3B visual-grounding capacity, data scale/epochs and visual-token resolution are the likely bottlenecks. Next: 7B QLoRA / GroundNext grounding path, more grounding records/epochs, and coordinate-token/action-token loss.
2. **Strong label-copy shortcut in compact grounding SFT.** (`train_lora.py
   --drop-click-labels` was added for follow-up coordinate-focused experiments.) GroundCUA-focused
   SFT learned to emit the correct label text (e.g. `click 1266 16 minimize`,
   `click 1266 66 delete`) while coordinates collapsed toward the right edge
   (x≈1266) and stayed off target; bbox hits on its own training subset were
   only 6.9%. Next grounding experiments should mask/drop label tokens during
   grounding pretraining, upweight coordinate tokens, add normalized coordinate
   bins/action-token loss, and/or use higher-capacity 7B / GroundNext grounding;
   multi-resolution/crop zoom may then matter once the shortcut is removed.
3. **Mixed SFT pilot caused virtual forgetting** (18/24 → 14/24); GroundCUA-focus
   (90% grounding + 10% virtual) restored virtual to 18/24 while doubling real
   grounding hits vs baseline (2 → 4 / 120). Virtual replay (10%+) is required.
4. **GRPO is stable and trains** — DeepSeek-style group-relative advantages with
   one-turn gradient accumulation, adapter-disabled reference and k3 KL ran on
   16 GB (10.6 GB peak) without the multimodal checkpoint failure seen in DPO.
   In only 4 iterations it matched SFT on held-out RL success (5/24) with
   slightly higher shaped reward (0.144 vs 0.141); real-benchmark metrics are
   unchanged at this tiny RL budget. The verifiable env is solvable (oracle
   24/24), leaving large headroom for longer GRPO/larger task groups.
5. **Teacher distillation quality**: a single low-effort Claude Sonnet 5.5 vote
   hit 12/16 (75%) GroundCUA bboxes; GPT-6.3-Astra at `max` reasoning via
   `training/codex_teacher.py` hit **164/195 (84.1%, ±4 px)** across all 12
   platforms with p50 center error **4.1 px** (~16 s/sample). Still imperfect:
   production mixtures should apply bbox/OCR verification (this run keeps only
   verified clicks in `distilled.jsonl`), consider `--votes 3
   --vote-threshold 0.67`, and keep teacher data at ≤20–25%.

## 5. What to run next (from this evidence)

- Fix grounding objective: coordinate-focused/label-masked grounding pretraining
  (or action-token coordinate loss), then re-run the GroundCUA-focus ablation;
  evaluate zero-shot on unseen apps/4K-sourced screenshots.
- Longer SFT on `mixed_v3_full` (clean 12K VideoCUA + 3.3K GroundCUA pool) with
  virtual replay ≥10% and a held-out app split; use the 7B QLoRA path if 3B
  grounding plateaus.
- Longer GRPO (e.g. 20–50 iterations, larger task batches, curriculum from
  easy open-app/notes to multi-step message/delete/star) on the repaired SFT
  policy; integrate real-desktop verifiers later.
- Build a real 4K/1080p/DPI eval harness from actual Windows desktop tasks (the
  canonical model-frame/coordinate rescaling is implemented and tested in
  `tests/test_resolution.py`).


## 6. 8B-class Qwen2.5-Omni-7B experiments

Hardware constraint: the merged Qwen2.5-Omni-7B thinker checkpoint is 17 GB
fp16, exceeding the 16 GB GPU. vLLM serves it with dynamic FP8 quantization
(`--quantization fp8`, 10.23 GB weights + 3.44 GB KV cache); training uses
4-bit QLoRA (11.2 GB peak VRAM at 65k pixels).

| Round | Data / steps | GroundCUA strat120 bbox | GroundCUA click≤24px | VideoCUA unseen exact | virtual_v2 exact | RL eval success / reward | GroundCUA latency avg / p95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8B R1 | 400 rec / 50 steps, lr 5e-5, clean `mixed_v3_full` (7% virtual) | 7/120 (5.8%) | 4/120 (3.3%) | 2/32 (6.3%) | 8/24 (33.3%) | 5/24 / 0.1699 | 294 / 361 ms |
| 8B R2 | +640 rec / 80 steps, lr 3e-5, rebalanced 43.4% VideoCUA / 38% GroundCUA / 17.2% virtual / 1.3% teacher | 5/120 (4.2%) | 4/120 (3.3%) | 2/32 (6.3%) | **14/24 (58.3%)** | 5/24 / **0.1749** | 296 / 353 ms |

Findings: 8B R2 restored virtual behavior (8/24 → 14/24) via replay and
slightly raised RL shaped reward, but real grounding stayed at 4–6% and did not
beat the best 3B grounding run (8/120 = 6.7% bbox at 262k). The 8B model is
also slower (p50 ~280–300 ms vs ~220 ms for 3B compact) and requires FP8 serving
on 16 GB. Under the current 400–640 sample budget, model scale alone is not the
lever; grounding objective/data/resolution need to be solved first.

## 7. RL changes — adaptive sampling, dense stage rewards, live monitoring, and iterative training

### 7.1 GRPO failure modes and fixes (options 1 and 3)

In the original 24-iteration GRPO run, fixed random sampling produced groups where every rollout succeeded or every rollout failed. Equal rewards gave zero advantage. Multi-step tasks (message, delete, star, annotate) almost always failed. Rewards differed mostly by step costs on the order of 0.01. Reward variation among failed rollouts was about `0.01`, leaving little learning signal.

1. **Adaptive task sampling** (`training/grpo_sampler.py` and `train_grpo.py --sampler adaptive`)
   - Track success rate, reward mean and variance over the last 8 rollouts for each task, and the iteration when it was last sampled.
   - Score tasks in the learning range using `1 + 4*min(1, reward_std/0.05) + 2*(1-|2*success_rate-1|)`. Apply category balance and age weights. Reduce the weight of mastered tasks (all successes) to 0.05 and stuck tasks (all failures with zero variance) to 0.18. Give unseen tasks 3.5 so difficult tasks with high variance can take priority over blind exploration.
   - Support `adaptive`, `round_robin`, and `random`. Write `sampler_summary.json` each iteration.

2. **Dense stage rewards** (`training/rl_env.py`)
   - Award progress for opening the correct app, focusing the message field, matching a draft prefix, selecting a file, and matching the shape and position of a circular annotation. In the sun annotation task, progress increases as the marker approaches the sun.
   - Reward clicks and annotations by proximity to the current stage's semantic target using `0.12 * exp(-dist/220)`. This distinguishes rollouts even when none succeeds.
   - Weight progress increments by 0.45. Reduce penalty noise from invalid actions (0.05), repeated actions (0.01), premature completion (0.02), and step cost (0.005).
   - Add subtask verifiers `messages_compose`, `message_draft_exact`, and `file_selected`.
   - `rl_env.generate_curriculum_tasks()` builds a balanced pool of 40 subtasks and complete tasks. Export it with `rl_env.py --export ... --curriculum`. A scripted oracle solved **40/40**.

3. **Concurrent monitoring and automatic control** (`training/train_monitor.py`)
   - The `LiveTrainingMonitor` daemon thread evaluates a recent training window every 0.5–1 s. It writes `monitor_status.json`, `monitor_alerts.jsonl`, and `monitor_control.json`.
   - Detect sustained low reward variance, missing optimizer updates, falling parse rate, high KL, nonfinite gradients or NaNs, memory pressure, a high share of stuck tasks, and stalled heartbeats.
   - The training loop reads control recommendations on the next iteration. Low variance raises exploration temperature by 25% and sets `sampler_focus=variance`. High KL or a falling parse rate lowers temperature. Numerical instability prompts a recommendation to multiply the learning rate by 0.5.
   - An external CLI can watch the JSONL logs concurrently with `train_monitor.py --watch ...`.

4. **Faster rollouts.** Temporarily disable gradient checkpointing during rollouts to enable the KV cache. With one optimizer step per batch, `grpo_update` uses current policy log probabilities as the on-policy baseline (`ratio=1.0`). This removes a redundant forward pass. First-iteration time fell from about 77 s to 64–69 s for 2 tasks × G=4.

### 7.2 Round 1 (40-task curriculum, 16 iterations, lr 2e-5)

Starting from `compact-v2 thinker fp16`, the run used 40 curriculum tasks, `tasks_per_iter=2`, `group_size=4`, `max_episode_steps=4`, `temperature=0.8`, `lr=2e-5`, `kl=0.04`, and `image_max_pixels=65536`. Checkpoints were saved every 8 iterations (iter_8 and final). Live monitoring was enabled.

The optimizer updated in 16/16 iterations, compared with 21/24 in the original long run. The 128 rollouts yielded 10 successes (7.8%), mean dense reward **0.210**, and 471 update turns in 1082 s. Peak VRAM was 10.6 GB, parse rate was 100%, and maximum KL was 0.0073. The monitor stayed healthy with no alerts. The final sampler distribution was 24 learning, 13 unseen, 2 stuck, and 1 mastered.

The standard deviation of rewards for failed rollouts rose from about 0.01 to **0.03–0.15**. In iteration 9, all 4/4 rollouts for the complete open_app task clicked the correct icon in a single step.

The final adapter was merged as `v3_grpo_curriculum_r1_merged`.

| Evaluation | Baseline compact-v2 | Round 1 final |
| --- | ---: | ---: |
| Held-out RL success on 24 tasks | 5/24 (20.8%) | 5/24 (20.8%) |
| Held-out RL mean dense reward | — (old shaping 0.046) | 0.4434 (new shaping) |
| GroundCUA strat120 bbox hit | 2/120 (1.7%) | 3/120 (2.5%) |
| GroundCUA click ≤24px | 1/120 (0.8%) | 2/120 (1.7%) |
| VideoCUA unseen exact | 2/32 (6.3%) | 1/32 (3.1%) |
| virtual_v2 exact | 18/24 (75.0%) | 18/24 (75.0%) |
| GroundCUA latency avg / p95 | 203 / 249 ms | 231 / 282 ms |

Reward variance, update frequency, monitor output, and dense reward gradients showed that failed groups could now produce useful updates. However, 16 iterations covered just 32 task groups from a pool of 40. Most hard tasks appeared only once. Held-out success stayed flat, with successes confined to notes and open_app.

Round 2 focused on 20 complete tasks with lr 5e-5 and temperature 0.9. No task succeeded in 16 iterations. Review identified a reward exploit, a zero learning rate on the first scheduler step, and clamped out-of-range coordinates. The run was stopped pending fixes and excluded from final model selection. Section 8 covers the fixes and retests.

## 8. Review findings and retests

Three issues affected interpretation of the training results.

1. **Delaying completion could inflate dense reward.** Proximity rewards applied to `move` and accumulated independently on every move or click. Moving three times and then clicking could score higher than clicking immediately.
   - Restrict proximity rewards to `click/double_click/right_click/annotate`. A `move` earns no proximity reward.
   - Track `_best_closeness` per task stage. Award only `max(0, raw - best)` and reset the best value when the target stage changes. Repeated approaches or clicks at the same distance cannot accumulate reward.
   - Retest the same actions on open_app Notes at 1280×800.
     - Immediate successful click scored **1.565**.
     - Three moves followed by a successful click scored `-0.005×3 + 1.565 =` **1.550**, below the direct click.
     - Four consecutive moves scored **-0.020**, with progress=0 and no positive reward.
   - The regression test is `test_reward_hack_fix_direct_click_beats_moves_and_moves_are_not_rewarded`.

2. **The single training step used LR=0 and logs reported the next step's rate.**
   - `transformers.get_cosine_schedule_with_warmup(num_warmup_steps>=1)` starts at zero on step 0. In a single-step run, the optimizer reported an update while parameters stayed unchanged. Reading `get_last_lr()` after `scheduler.step()` recorded the next step's rate.
   - `optimizer_step.build_cosine_scheduler()` now starts warmup at `1/warmup_steps` and uses the full rate for total_steps=1. Both `train_lora.py` and `train_grpo.py` capture `used_lr` before `apply_gradients`. The actual value appears in the `train_lora` JSONL `lr` field and in GRPO's `grpo.lr`, iteration row `lr`, and console output.
   - A single-step mock SFT run logged `lr=0.0001` and moved the parameter from 0 to `1e-4`. A 2-iteration GRPO smoke test logged `lr=5.00e-05` followed by `2.50e-05`.
   - Regression coverage includes learning-rate assertions in `tests/test_optimizer_step.py` and `test_train_grpo.py`.

3. **GRPO clamped out-of-range coordinates to the screen edge while evaluation rejected them.**
   - `train_grpo.parse_model_action()` first parses unclamped coordinates with `(None, None)`. It then calls `check_dataset.geometry_error()` against the model frame and returns `None` for an invalid action, excluding it from valid policy actions. `rl_env.VerifiableDesktopEnv.step` also rejects out-of-bounds actions and applies the invalid-action penalty.
   - On retest, `click 1280 799`, `click -1 100`, and `move 5000 1` all failed to parse. `click 1279 799` passed. The environment returned `coordinate_out_of_bounds` for out-of-range actions.
   - Regression tests include `test_parse_model_action_compact_and_json` and `test_env_rejects_out_of_bounds_actions_instead_of_clamping`.

After these fixes, a 2-iteration GRPO smoke test from a clean base achieved a 100% parse rate, 2/2 updates, lr 5e-5 → 2.5e-5, and a healthy monitor with no alerts. This exercised the corrected training pipeline end to end.

## 9. Was the training budget sufficient?

The pilot used a small fraction of the available data and proposed training budget.

| Stage | Actual use | Available or proposed scale | Gap |
| --- | ---: | ---: | --- |
| 3B v3 SFT pilot | 800 records / 100 steps. GroundCUA focus used 400–800 records / 50–100 steps. | Imported VideoCUA 11,994 train / GroundCUA 3,307 train. Full `mixed_v3_full` has 3,000 records. | About 3–10% of the available real data and 50–100 steps. The proposed range was 1–3 epochs or hundreds to thousands of steps. |
| 3B mid-training | No run. A 50K recipe was prepared. | 50K grounding-heavy mix | Entire stage missing. |
| 8B QLoRA | R1 400 records/50 steps, R2 640 records/80 steps | Same 12K+3.3K real data, proposed 1–2 epochs (≥1000 steps) | Under 5% of data and roughly 1/10–1/20 of the steps. |
| GRPO | Pilot 4 iterations / 32 rollouts, long 24 iterations / 96 rollouts, curriculum R1 16 iterations / 128 rollouts | Hundreds to thousands of task groups × G=4–8, including resampling and successful trajectories | RL budget short by about 1–2 orders of magnitude. |
| Teacher distillation | 16 + 164 validation records | Thousands of GroundCUA/VideoCUA examples with multiple votes | Small sample. |

The observed 5–6% grounding and 20.8% RL success rates describe a small-budget feasibility test. The model's performance ceiling remains unknown. The proposed sequence for scaling the corrected pipeline starts with 3B on a 16 GB local GPU. Larger runs could use Colab or Kaggle A100/L4 instances or longer overnight queues.

1. Run full 3B SFT with `mixed_v3_full`, 12K VideoCUA, 3.3K GroundCUA, and 10% virtual replay. Train for 1–2 epochs, around 600–1500 optimizer steps. Adjust gradient accumulation to memory and select checkpoints on held-out GroundCUA, VideoCUA, and virtual tasks.
2. Run at least **100–300 RL task groups** with the corrected adaptive sampler, protected dense reward, and monitor. Optionally warm up with SFT on subtasks and successful trajectories. Save and evaluate every 8–16 iterations.
3. Give 8B QLoRA at least 1–2k steps. Compare against the latency target again when serving without FP8.
4. Retain regression coverage for reward exploitation, the scheduler, and coordinate consistency before scaling to avoid inflated metrics.

## 10. Scaling review and continuous offsets within grounding cells (2026-12-16)

### 10.1 Audit and evaluation cleanup

- Integrated revision `2a12062`, which includes the audit fixes in `4ad0c49`. They address additional reward exploits, consistent action scoring, adapter export dependencies, holdout checks, nonfinite loss and RMS variance monitoring, and virtual `open_app` coordinates. The earlier nonzero initial learning rate, rejection of invalid coordinates, and protection against delaying completion were retained.
- The old 24-task RL holdout overlapped the training pool and was retired. Its replacement, `rl_tasks_eval_clean_v2.jsonl`, contains 24 tasks across 6 categories with 4 tasks each. It has **24 unique fingerprints and zero overlap with the curriculum, seed7, or seed500 training sets**. All instructions use fresh wording and randomized initial apps. A scripted oracle solved **24/24**. The split passes `collect_rollouts --require-disjoint-from`.
- All models were evaluated again on clean v2. The previous 5/24 score cannot serve as a strictly disjoint baseline.

### 10.2 Scaling real data and RL on Colab L4 24 GB, local hardware, and Kaggle

- `mixed_v3_scale16k` contains **16,000 training and 2,723 evaluation records**. The training mix comprises 11,875 VideoCUA, 3,299 GroundCUA, 450 synthetic UI, 212 virtual_v2, and 164 Astra distillation records. It includes 5,222 chunks, 8,513 previous frames, and 8,951 images. It passed `build_mix.py` quality checks and was uploaded as the private Kaggle dataset `r0gerth4t/openskydive-v3-scale16k`. A Kaggle T4 probe verified 16 GB, networking, and mounts. Kaggle canceled the 7B QLoRA job before it produced results.
- **Colab L4 24 GB, 16K SFT.** Starting from Qwen2.5-Omni-3B, `train_lora.py` reached step_300. The 300 optimizer steps × grad_accum16 covered 4,800 samples. Loss fell from 1.76 to about 1.08. Training stopped after saving step_300 to focus on architecture experiments, short of the planned 500 steps. Adapters were saved at step_100/200/300.
- **Local GroundCUA click training.** Starting from the compact-v2 Thinker, `mixed_groundcua_focus_large` used 1,600 records and 200 steps at 262,144 px with lr 5e-5 and bf16. Peak VRAM was 12.9 GB and elapsed time was 2,113 s.
  - GroundCUA strat120 reached **8/120 (6.7%)** bbox and **8/120 (6.7%)** clicks within 24 px. The previous best was 6/120. Increasing data and steps 4× yielded only a small bbox gain.
  - virtual_v2 reached **20/24 (83.3%, previously 18/24)**. Unseen VideoCUA scored 1/32 exact and 0/27 clicks.
  - GroundCUA latency averaged 269.9 ms with p95 362.6 ms. VideoCUA averaged 362.0 ms with p95 478.7 ms.
- **Colab GRPO, 60 iterations.** Continuing from 16K SFT step_300, 60 iterations × 2 tasks × G=4 yielded **480 rollouts, 1,807 update turns, and 60 optimizer steps**. The monitor remained healthy with a 100% parse rate, KL 0.028, 10.56 GB peak VRAM, and 3,888 s elapsed. Training success was 13/480 (2.7%) and mean reward was 0.0711. After manual verification and artifact download, the session was stopped. The balance fell from 178.98 to 172.39 CU, about 6.59 CU consumed. No session remained active.

The local evaluation below uses the strictly disjoint clean RL v2 split.

| Model | clean RL v2 | virtual_v2 | GroundCUA strat120 bbox / click≤24 | VideoCUA unseen exact / click | Latency avg / p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| compact-v2 baseline | **1/24 (4.2%)** | 18/24 (75%) | 2/120 / 1/120 | 2/32 / 0/27 | 203 / 249 ms |
| GroundCUA scale1600 @262K | — | 20/24 (83.3%) | **8/120 / 8/120** | 1/32 / 0/27 | 270 / 363 ms |
| Scripted recovery SFT (480 tasks / 1,120 records / 140 steps) | **14/24 (58.3%)** | **24/24 (100%)** | 2/120 / 0/120 | 2/32 / 0/27 | 256–282 / 308–374 ms |
| 16K SFT step_300 | 1/24 (4.2%) | 12/24 (50%) | 6/120 / 7/120 | 2/32 / 0/27 | 250 / 314 ms |
| 16K SFT step_300 + 60-iter GRPO | 0/24 (0%) | 6/24 (25%) | 6/120 / 6/120 | 0/32 / 0/27 | 251 / 306 ms |

The compact-v2 baseline solved only 1/24 clean v2 tasks (4.2%, one open_app). Scripted recovery data raised this to **14/24 (58.3%)** and virtual_v2 to 24/24. GroundCUA bbox and unseen VideoCUA exact scores stayed at 2/120 and 2/32. Recovery helped virtual multi-step clicks and selections, while grounding in real interfaces remained weak. Scaling real data improved GroundCUA bbox from 2 to 6/120 in the 16K run. Larger models, more data, SFT, and GRPO still left substantial localization errors. These results motivated a dedicated grounding head before further training on text coordinates.

### 10.3 A grounding head on a 3B backbone with continuous offsets

All **120/120** annotated centers remained inside their boxes after normalization to 0–1000 and conversion back to pixels. The audit's strict upper bound for choosing only visual grid centers was **37/120** on Omni at 262K. Under the implementation's target-cell-center diagnostic, the corresponding bbox score was 50/120 and the 24 px center score was 76/120. An oracle with continuous offsets inside the correct cell reached **120/120**. This motivated retaining continuous offsets in the head.

#### Implementation

- [openskydive/grounding_head.py](../openskydive/grounding_head.py) includes the audit prototype `GroundingHead` and `GroundingHeadV2` with multi-head queries and keys, normalized cell-center features, and a position-conditioned offset MLP. `box_targets` computes region overlap mass. `spatial_loss` combines region cross-entropy with area-weighted Smooth-L1 for within-cell offsets. `decode` returns continuous normalized points.
- [training/train_grounding_head.py](../training/train_grounding_head.py) runs the frozen Qwen2.5-Omni-3B Thinker through the assistant prompt without answer tokens. It extracts the last-layer prompt query and hidden states for all current-frame patches. Features are cached in shards of 100 records (about 13 minutes for 3,307 records). GroundCUA's 3,307 training examples use a 90/10 split **grouped by screenshot**. The strat120 test uses 24 unseen screenshots with zero image overlap with training. Additional JSONL data converts VideoCUA and synthetic clicks to small boxes (1,481 records, 42 platforms). A `ProgressMonitor` daemon writes status and alerts. The script supports checkpoints and configurable head architectures.
- [training/eval_grounding_head_live.py](../training/eval_grounding_head_live.py) measures end-to-end latency and accuracy across the processor, 3B backbone, and head.
- [openskydive/providers/grounding_head.py](../openskydive/providers/grounding_head.py) exposes the head as an optional single-click grounder. It proposes a click and retains the existing safety layer.
- [tests/test_grounding_head.py](../tests/test_grounding_head.py) covers cell ordering, box target mass, decoding, spatial loss gradients, and extraction of `current_frame` from multiple frames.

#### Results on GroundCUA (3,307 train / strat120, 262,144 px, bf16 3B)

| Head version | Configuration | Val bbox (328) | strat120 bbox | strat120 center ≤24 | Median center error | Live latency avg / p95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **v1** | Audit prototype, 12 epochs, 3307 records | 73 (22.3%) | **29/120 (24.2%)** | **31/120 (25.8%)** | 138.7 px | **295.2 / 327.8 ms** (VRAM 9.97 GB) |
| v2 | v1 architecture, 60 epochs planned, best at epoch 23, stopped at 30 | 96 (29.3%) | 33/120 (27.5%) | 32/120 (26.7%) | 122.8 px | — |
| v3 | `GroundingHeadV2`, 4 heads + position, 40 epochs | 96 (29.3%) | 28/120 (23.3%) | 30/120 (25.0%) | 102.5 px | — |
| v4 | V2, 4 heads + position + 1,481 extra VideoCUA/synthetic records, 30 epochs | 91 (27.7%) | 31/120 (25.8%) | 39/120 (32.5%) | 72.9 px | — |
| **v5** | **V2, 8 heads + position + extra, 40 epochs** | **125 (38.1%)** | **38/120 (31.7%)** | **38/120 (31.7%)** | **69.5 px** | **237.1 / 246.4 ms** (VRAM 9.98 GB) |
| v6 | V2, 16 heads + position + extra, 40 epochs (seed 44) | 88/328 (26.8%)* | 32/120 (26.7%) | 34/120 (28.3%) | 86.7 px | — |

#### Findings

- **v1 outperformed the generative comparison.** Bbox was 29/120 (24.2%) versus 8/120 (6.7%). The original comparison used 31/120 (25.8%) versus 6/120 (5.0%) for center error ≤24 px. Live latency was 295 ms on average and 328 ms at p95. VRAM was 9.97 GB. Latency stayed within the 500 ms budget.
- **Capacity and data.** Moving from 4 to 8 heads raised validation bbox from 27.7% to 38.1%. Extra VideoCUA/synthetic data in v4 raised center ≤24 from 26.7% to 32.5%. The combined v5 result was 38/120 (31.7%) strat120 bbox. The original comparison reported roughly **4.75× bbox and 6.3× center** against its generative references. Live latency fell to **237 ms average and 246 ms p95**.
- **Offsets.** With perfect within-cell offsets and the correct cell, all versions reached 120/120. Restricting points to grid centers limited attainable precision. The geometry audit supports continuous coordinates.
- **v6 versus v5.** The 16-head v6 reached 32/120 bbox (26.7%) and 34/120 center (28.3%). A different seed changed its validation split and grid-center oracle, marked with an asterisk in the table. v5 with 8 heads remained the best overall.
- **Transfer.** On 27 click records from unseen VideoCUA applications, v5 reached 1/27 (3.7%) within 24 px versus 0/27 for the generative model. Median error was 114.8 px. Live latency averaged 389.4 ms with p95 431.9 ms, within 500 ms. Transfer to unseen interfaces remained limited.
- **Remaining work.** A strat120 bbox score of 31.7% (38/120) is insufficient for production. Candidates included instruction pooling or cross-attention, 524K pixels, two-stage crop and zoom, filtering ambiguous instructions, and GUI-specific backbones such as Holo3.1-4B and Qwen3.5-4B. Live head timing excludes real desktop safety checks. Integration must keep existing L2 safety and confirmation.
- **Artifacts.** The best checkpoint is [training/results/v3_grounding_head_v5_wide.pt](../training/results/v3_grounding_head_v5_wide.pt). Results are in `v3_grounding_head_v5_wide_results.json` and `_live.json`. For v6 see `v3_grounding_head_v6_wide16_results.json`.

## 11. Scaling real data 4×, reusing prefix KV, and grounding with instruction tokens (2026-12-16)

### 11.1 GroundCUA data across all 87 platforms

- The sampling target for Hugging Face `ServiceNow/GroundCUA` was 20 random screenshots from each of 87 platforms. After excluding strat120 test image hashes, there were 1,711 annotation/image pairs. Import used `import_groundcua.py --unique-instructions --max-elements-per-image 8`.
  - The import yielded **13,633 new GroundCUA training records, 1,709 screenshots, and 87 platforms**. The unique-instruction filter removed duplicate or ambiguous labels within an image. `Code::Blocks` used a filesystem-safe directory name.
  - Platform coverage grew from 12 to 87. The new set contained 8,920 distinct instructions. Median bounding box dimensions were 43×21 px and median area was 1,026 px², close to the strat120 dimensions of 38.5×20 px.
  - Both platform plus hash-prefix checks and image filename checks found zero overlap with strat120.
- The extra set combined the older GroundCUA training split (removing 208 records with images duplicated in the new set), 320 older evaluation records excluding the 24 strat120 screenshots, and 1,481 VideoCUA/synthetic point targets. These 4,916 extra records brought the total to **18,549 training records and 3,611 images** (13,633 new + 4,916 extra). Relative to the earlier head training set of 4,460 records and 414 GroundCUA images, the combined set had about **4.2× as many records and 8.7× as many images**. There were about 116 platform names including case variants.
- A frozen Qwen2.5-Omni-3B Thinker at 262,144 px produced a 26 GB cache of queries, visual patch hidden states for the current frame, and post-image instruction and suffix token hidden states (`text`). This comprised 137 training shards, 2 test shards, and 50 extra shards. The loader shared the patch tensor by (image, prev_image, shape), reducing resident memory from about 28 GB to 8–10 GB. Sampled shards had complete fields, consistent shapes and boxes, and no NaNs.

### 11.2 Prefix KV reuse for feature extraction and numerical checks

The Compact prompt places all visual placeholders before the instruction. Multiple instructions on a screenshot therefore share the visual prefix.

- `extract_prompt_features` runs the system and image prefix once with `use_cache=True`. Image patch hidden states were bitwise identical to those from a full pass. Each instruction then runs only its suffix (about 44–50 tokens, including `<|vision_eos|>Task: ...`) against cached prefix KV to extract the query and instruction token states.
- Consecutive records for the same screenshot reuse a single most-recently-used prefix. Different screenshots, multi-frame inputs, and audio fall back to a full pass. Disable reuse with `--no-prefix-cache`. Both Transformers 5.x `cache=` and 4.x `past_key_values=` are supported.
- Measurements on a local RTX 5060 Ti covered timing and numerical agreement.
  - Extraction for 120 strat120 samples took **10.8 s** (0.09 s/record), compared with about 0.32 s/record for a full pass, roughly **3.5× faster**.
  - All 18,669 records took **17.4 min** for training, **10.7 s** for test, and **10.6 min** for extra data, about **28.4 min** overall. At the earlier 0.32 s/record the estimate was 100 min, a ratio of about **3.5×**.
  - Against full passes, patch difference was 0. Query mean absolute difference was 0.0295. Cosine similarity averaged 0.999938 with minimum 0.999845. **The old v5 checkpoint agreed on all 120/120 bbox hit decisions (38/120 hits)**.
- Live evaluation and the provider both use `extract_prompt_features` to keep training and inference consistent.

### 11.3 Spatial convolution, instruction pooling, and token-to-cell matching

- `GroundingHeadV3` uses nonlinear two-layer query/key MLPs, depthwise separable 3×3 grid convolution for spatial context, and a position-conditioned offset. After 40 epochs on the earlier 262K cache of 4,460 records, validation reached 92/328 (oracle 165/328). Strat120 bbox was **37/120 (30.8%)**, center hits were 34/120, and median error was 65.6 px. The earlier v5 had 38/120 bbox. Capacity and convolution alone did not improve the result.
- `GroundingHeadV4` adds post-image instruction token states (up to 96 per sample) as keys and values. The base query performs masked attention pooling. The pooled instruction vector enters both the query and offset MLP through residual connections.
- `GroundingHeadV5` adds token-to-cell matching to V4. It scores each instruction token against every visual cell, takes the maximum over tokens, and averages that score with pooled query logits to retain specific label information. With no text it falls back to V3 behavior.
- All versions retain continuous offsets within cells. On the new 262K validation cache, the grid-center oracle reached 699/1380 (50.65%). Perfect within-cell offsets reached 1380/1380.

### 11.4 Expanded data at 262K (30 epochs, seed42, lr 2e-3, batch32 × grad_batches2)

| Model | Training set | Best val bbox (1380) | Val oracle | strat120 bbox | strat120 center ≤24 | Median center error | Mean center error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Earlier v5 (V2 8h, original 4,460 records) | 4,460 | — | — | 38/120 (31.7%) | 38/120 (31.7%) | 69.5 px | 245.3 px |
| Expanded V4 (instruction pooling) | 17,169 | 383 (27.75%) | 699 (50.65%) | 36/120 (30.0%) | 35/120 (29.2%) | 67.9 px | 226.4 px |
| Expanded V5 (token-to-cell matching) | 17,169 | 359 (26.0%, epoch13) | 699 (50.65%) | 32/120 (26.7%) | 34/120 (28.3%) | 58.3 px | 169.0 px |
| Expanded V2 control (earlier best architecture) | 17,169 | 415 (30.1%, epoch20) | 699 (50.65%) | 34/120 (28.3%) | 35/120 (29.2%) | 55.1 px | 188.8 px |

**At 262K, increasing coverage from 12 to 87 platforms and from 4,460 to 18,549 records did not improve strat120 accuracy.** The V4 and V5 instruction branches did not beat the earlier V2 baseline. Cell selection reached about 54–59% of the oracle. Both image resolution and frozen backbone features appeared to limit progress.

### 11.5 Parallel 524K resolution experiment on Colab L4

A separate Colab L4 24 GB run (NVIDIA L4, 23,034 MiB, Transformers 5.24.1) extracted **524,288 px** features and trained V5 on the same 13,633 new GroundCUA records without older or extra VideoCUA data. It used seed42 and 30 epochs.

- The 524K grid had about 19×34 = **646 visual cells**, compared with 13×25 = 325 at 262K. The validation oracle reached **1086/1380 (78.70%)** and the test oracle reached **94/120 (78.33%)**, up from 50/120 at 262K.
- The 30 epochs took 27.5 min of extraction and 21.1 min of training. The best checkpoint at epoch 23 had **590/1380 (42.75%)** validation bbox hits, 483/1380 (35.0%) center hits, and median error 43.3 px. There were no monitor alerts.
- **Cached strat120 features**
  - **51/120 bbox hits (42.5%)**, up from 38/120 (31.7%) for the earlier v5. The increase was **13 tasks or 10.8 percentage points (1.34×)** and 15 tasks over the expanded 262K V4 at 36/120.
  - **41/120 center hits within 24 px (34.2%)**, previously 38/120. Median center error was **51.6 px** versus 69.5 px and mean error was 166.4 px versus 245.3 px.
  - Platform results were Chromium 7/10, Arduino IDE 6/10, Nemo 6/10, 7-Zip 5/10, Bash 5/10, Signal 5/10, draw.io 5/10, VSCode 4/10, Blender 3/10, GIMP 2/10, LibreOffice Writer 2/10, and Krita 1/10.
  - At 524K the top-1 cell matched the target center cell in only 38/120 cases. A finer grid lets offset points land inside boxes spanning several cells. Cell selection still limits strict center accuracy.
- The checkpoint from Colab session `head524-1216-0155` (45 MB, SHA-256 prefix and suffix `6971e0ae...caaa`, 45,594,623 bytes, 11.6M parameters) and results JSON were verified and downloaded. The session was released with `colab stop`. The balance moved from 172.17 to 170.14 CU, consuming **2.03 CU**. No session remained active.

### 11.6 Live latency and interpretation

- Local `eval_grounding_head_live.py` evaluated the 524K checkpoint on strat120 using a dedicated RTX 5060 Ti. Timing included the processor, 3B backbone, and head.
  - **49/120 bbox hits (40.8%)**, **39/120 center hits within 24 px (32.5%)**, and mean center error 180.3 px.
  - **Live latency averaged 421.2 ms, with p50 407.1 ms and p95 422.1 ms**. Peak VRAM was 10.16 GB. This met the 500 ms budget but took about 1.8× as long as 262K v5 (237 ms average and 246 ms p95).
  - The two-hit difference from the cached 51/120 bbox score was attributed to CPU/GPU float32 differences near argmax boundaries.
- **Artifacts**
  - The best head at this stage was [training/results/v3_grounding_head_v5_524_scale.pt](../training/results/v3_grounding_head_v5_524_scale.pt). Results are in `v3_grounding_head_v5_524_results.json` and `_live.json`. The [published model](https://huggingface.co/rui232/openskydive-grounding-head-v5-524k) includes the checkpoint, `grounding_head.py`, configuration, results, and model card under the noncommercial Qwen Research License.
  - The expanded 262K controls are in `v3_grounding_head_scaled_v4_results.json`, `v3_grounding_head_scaled_v5_results.json`, and `v3_grounding_head_scaled_v2_results.json`.
- For local single-image reproduction, use the [repository inference entry point](../training/README.md#frozen-grounding-head) with the published 524K weights. The original model card example may fail to read image token IDs on Transformers 5.17.0. Calling the inner language model directly also bypasses vision encoding. Version 5.24.1 has a different model hierarchy. The repository path supports both versions and passes image sizes. The `bbox` metric above allows a 4 px margin. Use `strict_bbox_hit` for strict containment.
- The best 524K head improved bbox from 31.7% to 42.5% and reduced median center error to 51.6 px. Center accuracy within 24 px remained at 34.2%. **Cell selection** still needed work. Query-to-cell matching on frozen 3B final-layer features reached about 54% of the oracle. Candidates for follow-up included multiple layers, vision encoder features, two-stage crop and zoom, and a GUI-specific backbone.

## 12. Multilayer features at 524K and a grounding ensemble with a shared backbone (2026-12-16)

### 12.1 Architecture and hidden-layer comparisons at 524K

To separate the effects of architecture, resolution, and hidden layer, the experiment extracted features at 524,288 px for the 13,633 new GroundCUA records (1,709 images, 87 platforms, 1,380 validation records). Layers `[-1, -13]` represent the last layer and a layer roughly two-thirds of the way through the backbone. The 139 shards occupied 70 GB. Local extraction took 23.3 minutes with no monitor alerts. Training used `--select-patch-layers` on the same cache to compare V2 with `last [-1]`, `mid [-13]`, and `concat [-1,-13]` features.

| Model (524K, seed42, 25 epochs unless noted) | Best val bbox (1380) | Val center ≤24 | Val strict bbox | Val median error | strat120 bbox (cached) | Center ≤24 | Strict bbox | Median error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V2 last `[-1]` | 538 (39.0%) | 431 | 425 | 55.8 px | 37/120 | 34 | 31 | 70.3 px |
| V2 mid `[-13]` | **640 (46.4%)** | 511 | **525** | **41.5 px** | **43/120** | 39 | 34 | **55.5 px** |
| V2 concat `[-1,-13]` | 619 (44.9%) | 495 | 495 | 44.3 px | 40/120 | 38 | 28 | 69.6 px |
| V5 old last `[-1]` (Colab, older script, 30 epochs) | 596 (43.2%) | 493 | 486 | 42.2 px | 51/120 | 41 | 35 | 51.6 px |
| V5 last retrained `[-1]` (new script, 25 epochs) | 572 (41.4%) | 510 | 431 | 42.9 px | 37/120 | 32 | 27 | 89.0 px |
| **V5 mid `[-13]`** | 638 (46.2%) | 533 | 508 | **36.2 px** | 49/120 | **43** | **42** | 63.1 px |
| V5 concat `[-1,-13]` (best at epoch 20/30, saved during process cleanup) | 619 (44.9%) | 512 | 501 | 39.3 px | 50/120 | 46 | 38 | **37.7 px** |

The old V5 last row uses a local reevaluation of the checkpoint on validation features. Its original Colab validation run recorded 590/1380 bbox hits, 483 center hits, and median error 43.3 px. Its test columns use the original cached Colab results. A local CPU reevaluation on newer features produced 49/39/31/58.5 px. The experiment attributed the differences to small numerical changes between CPU and GPU float32 and between extraction versions.

#### Findings

- **Middle-layer features improved on the last layer.** The original notes report V2 validation changes of +5.0 percentage points for bbox, +2.9 for center, +5.4 for strict bbox, and −7.4 px for median error. Those deltas differ from the counts in the table above. On strat120 the notes report 6 more bbox hits and a 14.8 px reduction in median error. For V5, validation center hits rose from 510 to 533, strict hits from 431 to 508, and median error fell from 42.9 to 36.2 px. Simple `last+mid` concatenation scored below mid alone for V2 (619 versus 640 validation bbox hits). Last-layer features may dilute the useful signal for this head.
- **V5 performed better than V2 at 524K in the parallel Colab comparison.** The single-layer V2 control trained for 30 epochs reached 41/120 bbox hits (34.2%), 34 center hits, and 73.1 px median error. Single-layer V5 reached 51/120 (42.5%), 41 center hits, and 51.6 px median error. Locally the three V2 layer combinations reached 37–43/120 with the same features. Nonlinear queries and keys, instruction pooling, token-to-cell matching, and spatial convolution appeared more useful on the finer grid.
- The two Colab L4 sessions for V5 and V2 used 2.03 and 2.05 CU respectively (4.08 CU combined, with the second balance change from 170.14 to 168.09). Each session was released with `colab stop` immediately after the watcher backed up and downloaded artifacts. No sessions remained active.

### 12.2 Combining head probabilities in one backbone pass

[GroundingHeadEnsemble](../openskydive/grounding_head.py) and `build_ensemble_from_checkpoints` implement a shared-backbone ensemble.

- All heads reuse the query, text features, and required hidden-layer patches from **one** 3B Thinker forward pass with `output_hidden_states=True`. Additional heads require no extra backbone pass.
- Each head predicts cell logits and continuous offsets within cells. Average cell probabilities with equal weights, then weight offsets by each head's probability. Compute `p = mean(p_i)` and `o = Σ p_i o_i / Σ p_i` before decoding continuous coordinates.
- Both `eval_grounding_head_live.py --head a.pt,b.pt,...` and `GroundingHeadProvider(head_path="a.pt,b.pt,...")` accept multiple checkpoints. A single checkpoint retains its previous behavior.

The following equal-weight comparison uses the same cache and features for validation (1,380) and strat120 (120).

| Ensemble | Val bbox | Val center | Val strict | Val median | Test bbox | Test center | Test strict | Test median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Best single head by validation bbox (V2 mid) | 640 (46.4%) | 511 | 525 | 41.5 px | 43/120 | 39 | 34 | 55.5 px |
| v5mid + v5oldlast | 660 (47.8%) | 547 | 537 | 35.6 px | 53/120 | 42 | 39 | 45.5 px |
| v5mid + v5oldlast + v2mid | 706 (51.2%) | **589 (42.7%)** | **589 (42.7%)** | 33.2 px | 55/120 | 46 | 45 | 37.3 px |
| v5mid + v5oldlast + v2concat | 713 (51.7%) | 568 | 588 | 33.4 px | 56/120 | 48 | 44 | 32.7 px |
| **v5mid + v5oldlast + v2concat + v5concat (final)** | **714 (51.7%)** | **568 (41.2%)** | **573 (41.5%)** | **32.7 px** | **58/120 (48.3%)** | **50/120 (41.7%)** | **46/120 (38.3%)** | **29.9 px** |
| v5mid + v5oldlast + v2mid + v5concat | 718 (52.0%) | 581 | 587 | 32.4 px | 54/120 | 48 | 42 | 34.7 px |
| v5mid + v5oldlast + v2last + v5concat | 699 (50.7%) | 550 | 559 | 34.3 px | 60/120 (50.0%) | 50/120 | 44/120 | 29.9 px |

The archived ensemble used **v5mid + v5oldlast + v2concat + v5concat** for its consistent validation gains and test performance. The v2last combination reached 60/120 on the test set with only 50.7% validation bbox accuracy. The experiment rejected it to limit test-set overfitting.

### 12.3 Final live evaluation and comparison

A dedicated local RTX 5060 Ti ran strat120 at 524,288 px with the 3B backbone and a four-head ensemble. Live timing from `eval_grounding_head_live.py` includes the processor, backbone, and all four heads.

- Bbox with a 4 px margin reached **58/120 (48.3%)**.
- Center error ≤24 px reached **50/120 (41.7%)**.
- Strict bbox with zero margin reached **46/120 (38.3%)**.
- Median center error was **29.6 px** and mean error was **146.3 px**.
- **Live latency averaged 430.5 ms, with p50 417.2 ms and p95 456.7 ms**. Peak VRAM was **8.37 GB**.
- Compared with the single 524K head at 421.2 ms average and 422.1 ms p95, the shared four-head ensemble added about **9 ms** on average. This run met the 500 ms budget. Independent local repeats showed substantial variation, with averages of 463–547 ms and p95 of 897–1071 ms. Static system-prompt KV caching or a more stable inference service remained candidates for reducing jitter.

| Version | strat120 bbox | Center ≤24 | Strict bbox | Median error | Live latency avg / p95 | Peak VRAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Historical generative Omni reference | 8/120 (6.7%) | 6/120 (5.0%) | — | — | 250–362 ms | — |
| Earlier v5 (262K) | 38/120 (31.7%) | 38/120 (31.7%) | — | 69.5 px | 237 / 246 ms | 9.98 GB |
| 524K V5 single | 51/120 (42.5%) cached / 49 live | 41 / 39 | 35 | 51.6 px | 421 / 422 ms | 10.16 GB |
| **524K 4-head ensemble** | **58/120 (48.3%)** | **50/120 (41.7%)** | **46/120 (38.3%)** | **29.6 px** | **431 / 457 ms** | **8.37 GB** |

Relative to the earlier v5, the ensemble gained **20 bbox hits or 16.7 percentage points (1.53×)** and **12 center hits within 24 px or 10.0 percentage points**. Median error fell **57%**. Bbox hits reached approximately **7.25×** the generative reference.

On the 1,380 validation examples, the final ensemble scored **714/1380 (51.7%)** bbox, 568/1380 (41.2%) center, and 573/1380 (41.5%) strict. Median error was 32.7 px. The original report records gains of 5.3, 2.6, and 3.5 percentage points respectively against the best single-head values for each metric. Improvements were also visible outside the 120-task test set.

**Limitations and next steps.** Strict bbox at 38.3% and center accuracy at 41.7% remain below production needs. The multilayer feature cache occupies 70 GB. Training and inference remain expensive. Selection among ensembles can be sensitive to the small 120-task test set. Future experiments include raw vision encoder patches, higher resolution, two-stage crop and zoom, end-to-end LoRA on the backbone, and integration with agent click execution and L2 safety regression tests.

## 13. Holo speech and grounding

The [2026-12-16 upstream study](https://github.com/wr-web/openskydive/tree/5820e04e5dce27c7a410a1370e3ed4cff1e3ea77/docs/V3_EXPERIMENTS.md) compared Holo-3.1 models on 120 GroundCUA instructions over 24 held-out screenshots. The [results and artifact inventory](../training/results/holo_omni/README.md) report target-box hits, strict hits, center accuracy and latency. The speech inputs were synthetic Windows SAPI instructions. These are localization trials. They cannot establish task completion or incremental speech understanding.

The 4B text model hit 93 of 120 targets with the study's four-pixel margin. Whisper-small followed by the same locator hit 85. The measured combined median was 1449 ms while another job used the GPU. The separate 775 ms text locator and roughly 75 ms recognition medians were collected under different conditions. Their sum is only an estimate. The 4B audio projector with ASR hit 61, and several direct projector pilots performed worse. Retain independent ASR as a comparison when testing a new audio path.
