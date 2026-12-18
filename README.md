# OpenSkydive

[![CI](https://github.com/k4rtikx/scogo-computer-use-agent/actions/workflows/ci.yml/badge.svg?branch=main&style=flat-square)](https://github.com/k4rtikx/scogo-computer-use-agent/actions/workflows/ci.yml) [![License](https://img.shields.io/badge/license-Apache--2.0-52C41A?style=flat-square&logo=apache&logoColor=white)](LICENSE) [![Python](https://img.shields.io/badge/python-3.10%2B-1677FF?style=flat-square&logo=python&logoColor=white)](pyproject.toml) [![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Omni%203B%20LoRA%20v2-722ED1?style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/rui232/openskydive-omni-3b-lora-v2) [![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Grounding%20Head%20524K-722ED1?style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/rui232/openskydive-grounding-head-v5-524k) [![GitHub stars](https://img.shields.io/github/stars/k4rtikx/scogo-computer-use-agent?style=flat-square&logo=github&color=1677FF)](https://github.com/k4rtikx/scogo-computer-use-agent/stargazers)

## Demo

![OpenSkydive 2048 loop test: an isolated Chrome window plays 2048 while the gateway streams one key command per step](assets/demo-2048.gif)

*Earlier isolated-browser 2048 loop test: the 3B policy sends 60 arrow-key steps in a narrowed setup. [Full MP4](assets/demo-2048.mp4)*

![OpenSkydive floating orb on a clean Windows desktop: it opens Chrome and 2048, sends four arrow commands, then plays 40 autonomous steps to score 104](assets/demo-orb-2048.gif)

*Floating orb on a clean Windows desktop: opens Chrome/2048, presses up/down/left/right, then plays 40 autonomous steps to score 104. [Full 3:04 MP4](assets/demo-orb-2048.mp4)*

OpenSkydive is a desktop assistant that can run on a personal GPU or a server shared by a small team. Give it a goal by voice or text. The desktop client shows proposals, requests confirmation, and executes approved actions. This independent, open-source alternative to Skydive has no affiliation with OpenAI.

**Development preview.** Windows has the most complete desktop support. macOS and Linux still have gaps in input, permissions, and takeover detection. Start with the virtual desktop. **A. Turn-based inference** supports existing vision APIs and a local 4B model behind a gateway. **B. Continuous sessions** are experimental.

[Quickstart](QUICKSTART.md) · [Architecture](docs/ARCHITECTURE.md) · [Routes](docs/ROUTES.md) · [Roadmap](docs/ROADMAP.md) · [Development guidelines](AGENTS.md)

## Choose what to test

Run commands from the repository root.

| Goal | Command | What it tests |
| --- | --- | --- |
| Check installation, UI, and action dispatch | `python -m openskydive demo` | A script operates simulated apps, files, and websites on a virtual desktop. No model calls. |
| Check whether a model can act on screenshots | Start the [local model and gateway](QUICKSTART.md), then run `npm --prefix desktop run start:virtual` | A real model operates a virtual desktop. Check the final state, unwanted actions, and when the agent stops. |

The [4B model trials](benchmarks/2026-12-16-architecture-a.json) include independent checks of the open application, annotation location, selected file, and typed text. A synthetic speech test exposed a truncated English transcript and an extra click. The [evaluation report](docs/EVALUATION.md) includes the conditions and failures. Earlier demonstration footage lacks a verifiable model trace.

On ten [virtual desktop tasks](docs/EVALUATION.md#holo-31-4b-on-vllm), [Holo 3.1 4B on local vLLM](docs/VLLM.md) completed ten with keyboard input in both Step and Continuous. Continuous with separate ASR completed six. The [earlier comparison](docs/EVALUATION.md#local-trials-of-continuous-inference-b) covers Omni, SGLang and speech options. Start with Guide and review transcripts before sending. Real desktop reliability remains unverified.

## Configure a task

Open desktop settings, choose an inference architecture, and configure its preset on the same page.

| Preset | What you need | When to use it |
| --- | --- | --- |
| A · Direct API | An endpoint that accepts screenshots, a model, credentials if required, and an action format | Use an existing vision API, Ollama, or an OpenAI-compatible service. Optionally transcribe on the same endpoint or a separate Whisper-compatible service. |
| A · Direct API with [Codex CLI](QUICKSTART.md#try-codex-cli) | Existing CLI login and an optional model override | Experimental. Screenshots and instructions go to OpenAI. Choose an independent speech service or leave the microphone off. |
| A · Step gateway | An OpenSkydive gateway URL and optional token | Run on a consumer GPU or a shared server. Choose gateway ASR, independent transcription, or experimental whole-clip Omni input. |
| B · Continuous stream | A gateway advertising `continuous.v1` | Stream changing frames during speech. Use native audio on local Omni, a separate streaming recognizer, streaming ASR at the gateway or keyboard only. See the [local setup](QUICKSTART.md#b-local-audiovisual-streaming-on-one-gpu). |
| B · Realtime compatibility | A task-bound Realtime adapter | Keep an existing provider connection. Initial audio may be buffered. |

In B, enabling the HUD microphone also starts sending screen updates to the policy gateway, even between tasks. Stop the microphone to end this session. With independent ASR the recognizer receives the audio and the policy receives only the final text and screen observations.

Review the data destinations and execution policy before saving. Choose keyboard-only input to keep the microphone off. The [configuration matrix](docs/ROUTES.md) explains speech recognition, inference, action formats, and permissions.

The reference deployment uses A's step gateway with SGLang and Qwen3-VL-4B. The gateway translates constrained Compact commands to `actions.v2`. Direct and gateway requests share one client execution loop for read-only annotations, corrections, confirmation, and user takeover. A `done` event reports termination. General outcome verification, automatic planning, and cross-platform control readback are on the [roadmap](docs/ROADMAP.md).

## Models and training

The desktop client and inference gateway share an action protocol. The [v4 export guide](docs/V4_LOCAL.md) explains how to serve an Omni policy for screenshot-based actions and refine click targets with a local Holo model. The [training notes](docs/V4_1080P_RL.md) cover supervised fine-tuning, reinforcement learning experiments, and the differences between checkpoints. See the [recording notes](assets/README.md) for the limits of the upstream demonstrations.

## Before using a real desktop

- Real input affects the foreground application. Start with Guide. Switch to Strict if you need input after checking the behavior. Models can propose additional actions after reaching the goal. Press `Ctrl/Cmd + Shift + X` to stop.
- The inference service receives screenshots and task text. Review the separate boundaries for speech, recording, external planning, and accessibility data in [Safety and privacy](docs/SAFETY.md).
- The [documentation index](docs/README.md) covers other providers, multimodal experiments, cache optimizations, and training. Each has its own validation scope.

## Development

Python 3.10+ · [Desktop client](desktop/README.md) · [Apache-2.0](LICENSE)

```bash
python -m pip install -e ".[dev]"
python -m pytest
```

Run the [virtual model check](QUICKSTART.md) before enabling real input. Model weights and datasets have their own terms.
