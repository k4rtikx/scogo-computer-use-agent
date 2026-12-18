# Holo-3.1 & Omni audio-locator experiment results

This summary records [upstream measurements and raw JSON files](https://github.com/wr-web/openskydive/tree/5820e04e5dce27c7a410a1370e3ed4cff1e3ea77/training/results/holo_omni). The per-example dumps remain in the upstream archive. The current integration has not rerun this experiment.

All numbers are on the held-out GroundCUA `strat120` set (120 instructions,
24 unseen screenshots). `bbox` uses a 4 px margin; `strict` is margin 0;
`center` counts predictions within 24 px of the annotated box center.

| Experiment | bbox | strict | center | median err | p50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Holo-3.1-0.8B graph (text) | 76/120 (63.3%) | 73/120 (60.8%) | 67/120 (55.8%) | 14.3 px | 270 ms |
| Holo-3.1-4B graph (text) | 93/120 (77.5%) | 88/120 (73.3%) | 87/120 (72.5%) | 8.4 px | 775 ms |
| Holo-3.1-9B 4-bit NF4 (text) | 91/120 (75.8%) | 89/120 (74.2%) | 84/120 (70.0%) | 7.65 px | 1674 ms |
| Whisper-small ASR + Holo-0.8B graph | 74/120 (61.7%) | 72/120 (60.0%) | 66/120 (55.0%) | 15.6 px | 367 ms |
| Whisper-small ASR + Holo-4B graph | 85/120 (70.8%) | 84/120 (70.0%) | 80/120 (66.7%) | 9.49 px | 1449 ms* |
| Soft text embeddings, target slot (0.8B, K=8) | 67/120 (55.8%) | 65/120 (54.2%) | 62/120 (51.7%) | 21.5 px | 990 ms* |
| Soft text embeddings, target slot (4B, K=8) | 87/120 (72.5%) | 85/120 (70.8%) | 80/120 (66.7%) | 8.0 px | 1080 ms |
| Audio projector regression, 0.8B, oracle transcript | 58/120 (48.3%) | 55/120 (45.8%) | 54/120 (45.0%) | 56.0 px | 641 ms |
| Audio projector Omni, 4B, ASR end-to-end | 61/120 (50.8%) | 60/120 (50.0%) | 60/120 (50.0%) | 32.0 px | 1202 ms |
| Audio projector Omni, 9B 4-bit, ASR end-to-end | 56/120 (46.7%) | 55/120 (45.8%) | 56/120 (46.7%) | 29.4 px | 1621 ms |
| Encoder-frame projector + LoRA, 690 pilot | 5/120 (4.2%) | 5/120 (4.2%) | 5/120 (4.2%) | 523 px | 711 ms |
| Target-slot decoder-hidden adapter, 690 pilot | 8/120 (6.7%) | 8/120 (6.7%) | 8/120 (6.7%) | 362 px | 704 ms |

\* Latency measured while another GPU job was encoding features concurrently;
see [the experiment notes](../../../docs/V3_EXPERIMENTS.md#13-holo-speech-and-grounding) for context.

## Files in the upstream archive

- `holo_strat120_graph.json`, `holo4b_strat120_graph.json`,
  `holo9b_4bit_strat120.json` — Holo text locator evaluations.
- `holo_omni_pipeline_eval.json`, `holo_omni_pipeline4b_eval.json` —
  Whisper-small ASR + Holo pipeline evaluations.
- `pretrain690_zeroshot_oracle.json`,
  `pretrain_encoder_all_zeroshot_oracle.json`,
  `pretrain_decoder_all_zeroshot_oracle.json` — projector regression
  zero-shot diagnostics.
- `soft_target_slot_8.json`, `soft_target_slot_4b_8.json` — resampled text
  embedding target-slot ceilings.
- `holo_omni_pilot2_eval.json`, `holo_omni_v3_pilot1_oracle.json` — failed
  native audio-adapter pilots.
- `omni_4b_norm_audio_eval.json`, `omni_9b4bit_norm_audio_eval.json` — normalized transcript audio projector on Holo-4B / Holo-9B 4-bit (ASR end-to-end).

Code lives in `training/holo_omni_common.py`,
`training/train_holo_omni_audio.py`, `training/pretrain_holo_audio_projector.py`,
`training/eval_holo_omni_audio.py`, `training/eval_holo_soft_target_slot.py`
and `training/eval_holo_omni_pipeline.py`.
