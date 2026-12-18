# OpenSkydive documentation

A provides turn-based inference. B is an independent experiment in continuous sessions. For current behavior, use reproducible tests and the implementation. For planned behavior, use the latest applicable architecture decision.

## Find a guide

| Question | Where to look |
| --- | --- |
| How do I try a real model? | [Quickstart](../QUICKSTART.md) · [Desktop launch modes](../desktop/README.md) |
| What are the development rules? | [AGENTS.md](../AGENTS.md) · [Claude entry point](../CLAUDE.md) · [Decision log](DECISIONS.md) |
| Which component owns each step and when does control return to the user? | [Architecture v1](ARCHITECTURE.md) |
| How do presets, speech, caches, model providers, and action formats fit together? | [Routes and compatibility](ROUTES.md) |
| What leaves the device and what can execute? | [Safety and data boundaries](SAFETY.md) |
| What comes next and how can changes be rolled back? | [Roadmap](ROADMAP.md) |
| How do we measure latency, correctness, and cost? | [Evaluation protocol](EVALUATION.md) · [A virtual desktop trials](../benchmarks/2026-12-16-architecture-a.json) · [Trial harness](../benchmarks/turn_smoke.py) · [Earlier virtual CLI trials](../benchmarks/2026-12-16-virtual-cli.json) · [Diagnostic snapshot](../benchmarks/2026-12-16-4070.json) · [Historical media](../assets/README.md) |
| How do we detect unintended changes to defaults? | [Contract tests](../tests/test_maintenance_contract.py) |
| What did the local speech and video experiments measure? | [B results and limitations](EVALUATION.md#local-trials-of-continuous-inference-b) · [Per-trial results](../benchmarks/2026-12-17-continuous.json) · [Media replay](../benchmarks/continuous_smoke.py) · [Speech task replay](../benchmarks/voice_replay.py) |
| How do I load a merged Omni policy? | [Experimental v4 export and optional Holo refinement](V4_LOCAL.md) |

## Research and historical material

These pages preserve earlier experiments and reproduction instructions. Their recommendations and priorities do not define current product defaults.

- **Systems** — [Latency and tiers](LATENCY_AND_TIERS.md), [full duplex](FULL_DUPLEX.md), [SGLang baseline experiments](BASELINE_OPTIMIZATIONS.md), [Qwen vision streaming](QWEN_STREAM.md), [Holo 4B on local vLLM or SGLang](VLLM.md).
- **Upstream results** — [v4 training, grounding and reinforcement learning](V4_1080P_RL.md) and [Holo speech experiments](../training/results/holo_omni/README.md). These are external measurements.
- **Offline training** — [Tools and scripts](../training/README.md), [Omni training](OMNI_TRAINING.md), [earlier training plan](TRAINING_PLAN.md), [v3 experiments](V3_EXPERIMENTS.md), [datasets and models](DATASETS_AND_MODELS.md), [synthetic UI data](SYNTHETIC_UI_DATASET.md).
- **Examples and research** — [Virtual desktop tasks](../examples/tasks.md), [historical product research](REVERSE_ENGINEERING.md). Hypotheses about other products do not establish how they work.
- **History** — To inspect the earlier architecture description in a checkout containing that revision, run `git show b19c86d:docs/ARCHITECTURE.md`. Keep a single current specification.
