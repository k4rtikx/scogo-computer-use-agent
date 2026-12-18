"""Online GRPO (Group Relative Policy Optimization) post-training for OpenSkydive.

DeepSeek-style GRPO with verifiable desktop rewards:

1. For each task, the current policy samples a group of ``G`` rollouts in
   ``rl_env.VerifiableDesktopEnv`` (multi-step action episodes).
2. Rewards are verifier-based (success + shaping + penalties). Group-relative
   advantages ``(r - mean) / (std + eps)`` replace a learned critic/value model.
3. The policy is updated with a PPO-style clipped surrogate on the generated
   compact/JSON action tokens plus a k3 KL penalty against the reference policy
   (the same model with the GRPO LoRA adapter disabled; no second model copy).
4. A single update per sampled batch uses detached current log-probs as the
   old policy. Ratio=1 and clip_fraction=0 by construction in this mode.
   Reference log-probs use eval/no-grad. Gradients accumulate one turn at a time.

Example (3B compact L2, after SFT adapter ``qwen25-omni-3b-compact-v3``)::

    python training/train_grpo.py \
      --model training/cache/Qwen2.5-Omni-3B \
      --init-adapter training/outputs/qwen25-omni-3b-compact-v3 \
      --compact --n-tasks 128 --group-size 4 --tasks-per-iter 4 --iterations 8 \
      --temperature 0.8 --max-new-tokens 16 --kl-coef 0.04 --clip-eps 0.2 \
      --image-max-pixels 65536 --lr 1e-5 \
      --output training/outputs/qwen25-omni-3b-compact-v3-grpo \
      --results training/results/3b_compact_v3_grpo_summary.json
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import random
import sys
import tempfile
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any, Iterator

if sys.platform == "win32":
    os.environ.setdefault("USE_HUB_KERNELS", "NO")

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAINING_DIR = Path(__file__).resolve().parent
for _path in (REPO_ROOT, TRAINING_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from omni_common import build_messages  # noqa: E402
from omni_lora import lora_targets, trainable_by_branch  # noqa: E402
from omni_response import response_logits  # noqa: E402
from optimizer_step import apply_gradients, build_cosine_scheduler  # noqa: E402
from adapter_metadata import save_adapter  # noqa: E402
from training.action_eval import first_action  # noqa: E402
from grpo_sampler import AdaptiveTaskSampler  # noqa: E402
from train_monitor import LiveTrainingMonitor  # noqa: E402
from openskydive.omni_images import configure_image_pixels, image_grid_info  # noqa: E402
from rl_env import EnvTask, VerifiableDesktopEnv, load_tasks as load_task_suite, task_fingerprint, verify_desktop  # noqa: E402

_IMPORT_ERROR: Exception | None = None
try:
    import torch  # noqa: E402
    import torch.nn.functional as F  # noqa: E402
    from peft import LoraConfig, PeftModel, get_peft_model  # noqa: E402
    from transformers import (  # noqa: E402
        Qwen2_5OmniProcessor,
        Qwen2_5OmniThinkerForConditionalGeneration,
    )
except Exception as _exc:  # noqa: BLE001
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    _IMPORT_ERROR = _exc


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def fail(msg: str) -> None:
    print(f"error: {msg}", file=sys.stderr)


# ----------------------------------------------------------------- pure helpers
def group_advantages(rewards: list[float], *, eps: float = 1e-4) -> list[float]:
    """DeepSeek GRPO group-relative advantage: (r - mean) / (std + eps)."""
    if not rewards:
        return []
    n = float(len(rewards))
    mean = sum(float(r) for r in rewards) / n
    var = sum((float(r) - mean) ** 2 for r in rewards) / n
    std = math.sqrt(var)
    if std <= eps:
        return [0.0 for _ in rewards]
    return [(float(r) - mean) / (std + eps) for r in rewards]


def clipped_surrogate_scalar(ratio: float, advantage: float, clip_eps: float) -> float:
    unclipped = ratio * advantage
    clipped = max(1.0 - clip_eps, min(1.0 + clip_eps, ratio)) * advantage
    return min(unclipped, clipped)


def parse_model_action(raw_text: str, screen_size: tuple[int, int], *, compact: bool) -> dict[str, Any] | None:
    """Parse one model completion into an action dict (or None on failure).

    Coordinates are parsed *without* clamping and validated against the model
    frame exactly like ``eval_real_l2.py`` / dataset geometry checks; an
    out-of-frame action is rejected instead of being silently pinned to the
    screen edge.
    """
    try:
        return first_action(raw_text or "", screen_size, compact=compact).to_dict()
    except (ValueError, TypeError, OverflowError):
        return None


def history_to_strings(history: list[dict[str, Any]]) -> list[str]:
    out: list[str] = []
    for item in history:
        if isinstance(item, str):
            out.append(item)
            continue
        desc = str(item.get("describe") or (item.get("action") or {}).get("type") or "?")
        ok = "ok" if item.get("ok") else "FAILED"
        out.append(f"{desc} -> {ok}: {item.get('detail', '')}")
    return out


def load_tasks(path: Path | None, *, n_tasks: int, seed: int, max_episode_steps: int) -> list[EnvTask]:
    return load_task_suite(path, n_tasks=n_tasks, seed=seed, max_steps=max_episode_steps)


# --------------------------------------------------------------- model helpers
def _move_tensors(enc: dict[str, Any], device: Any, dtype: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in enc.items():
        if not torch.is_tensor(v):
            continue
        out[k] = v.to(device=device, dtype=dtype) if v.is_floating_point() else v.to(device=device)
    return out


def encode_prompt(
    processor: Any,
    record: dict[str, Any],
    data_dir: Path,
    *,
    compact: bool,
    device: Any,
    dtype: Any,
) -> dict[str, Any]:
    msgs = build_messages(record, data_dir, include_target=False, compact=compact)
    enc = processor.apply_chat_template(
        msgs,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    enc.pop("token_type_ids", None)
    return _move_tensors(dict(enc), device, dtype)


def extend_inputs(prompt_inputs: dict[str, Any], completion_ids: Any) -> tuple[dict[str, Any], int, int]:
    batch = dict(prompt_inputs)
    plen = int(prompt_inputs["input_ids"].shape[1])
    clen = int(completion_ids.shape[1])
    batch["input_ids"] = torch.cat([prompt_inputs["input_ids"], completion_ids], dim=1)
    mask_dtype = prompt_inputs["attention_mask"].dtype
    batch["attention_mask"] = torch.cat(
        [prompt_inputs["attention_mask"], torch.ones((1, clen), dtype=mask_dtype, device=completion_ids.device)],
        dim=1,
    )
    return batch, plen, clen


def completion_logprobs(logits: Any, completion_ids: Any, plen: int, clen: int) -> Any:
    """Per-token log-probs of the completion tokens (shape [batch, clen])."""
    start = plen - 1
    return _token_logprobs(logits[:, start : start + clen, :], completion_ids)


def _token_logprobs(logits: Any, completion_ids: Any) -> Any:
    log_probs = torch.log_softmax(logits.float(), dim=-1)
    return torch.gather(log_probs, 2, completion_ids.long().unsqueeze(-1)).squeeze(-1)


def forward_logprobs(
    model: Any, prompt_inputs: dict[str, Any], completion_ids: Any, *, response_only: bool = False
) -> Any:
    batch, plen, clen = extend_inputs(prompt_inputs, completion_ids)
    if response_only:
        return _token_logprobs(response_logits(model, batch, plen), completion_ids)
    outputs = model(**batch)
    return completion_logprobs(outputs.logits, completion_ids, plen, clen)


def save_image(image: Any, images_dir: Path, cache: dict[str, str]) -> str:
    digest = hashlib.sha1(image.convert("RGB").tobytes()).hexdigest()
    if digest in cache:
        return cache[digest]
    rel = f"images/{digest[:20]}.jpg"
    dest = images_dir.parent / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        image.convert("RGB").save(dest, format="JPEG", quality=85)
    cache[digest] = rel
    return rel


async def collect_group(
    *,
    task: EnvTask,
    group_size: int,
    model: Any,
    processor: Any,
    args: argparse.Namespace,
    work_dir: Path,
    image_cache: dict[str, str],
    device: Any,
    dtype: Any,
    seed: int,
    first_image_batch: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[float], list[float]]:
    eos_id = getattr(processor.tokenizer, "eos_token_id", None)
    pad_id = getattr(processor.tokenizer, "pad_token_id", None) or eos_id
    rollouts: list[dict[str, Any]] = []
    rewards: list[float] = []
    task_copy = EnvTask(
        task_id=task.task_id,
        instruction=task.instruction,
        category=task.category,
        verifier=task.verifier,
        params=dict(task.params),
        max_steps=min(int(task.max_steps), int(args.max_episode_steps)),
        initial_state=dict(task.initial_state),
    )
    # During rollouts we only need forward/generate; disabling gradient
    # checkpointing lets KV caching work (use_cache=True), substantially
    # speeding up multi-turn generation. Re-enabled before grpo_update.
    base_model = model.get_base_model() if hasattr(model, "get_base_model") else model
    had_gc = bool(getattr(base_model, "is_gradient_checkpointing", False))
    if had_gc and hasattr(base_model, "gradient_checkpointing_disable"):
        base_model.gradient_checkpointing_disable()
    prev_use_cache = bool(getattr(model.config, "use_cache", False))
    model.config.use_cache = True
    model.eval()
    for gi in range(max(1, int(group_size))):
        env = VerifiableDesktopEnv(max_steps=task_copy.max_steps)
        obs = await env.reset(task_copy, seed=seed + gi, task_index=gi)
        steps: list[dict[str, Any]] = []
        prev_rel: str | None = None
        while not env.done:
            image_rel = await asyncio.to_thread(save_image, obs["screen"], work_dir / "images", image_cache)
            record = {
                "task": task_copy.instruction,
                "image": image_rel,
                "prev_image": prev_rel,
                "history": history_to_strings(obs.get("history") or []),
                "screen_size": list(obs["screen_size"]),
                "target_kind": "single",
                "category": task_copy.category,
            }
            with torch.no_grad():
                prompt_inputs = encode_prompt(
                    processor, record, work_dir, compact=args.compact, device=device, dtype=dtype
                )
                if first_image_batch is not None and not first_image_batch:
                    first_image_batch.update(image_grid_info(processor, prompt_inputs))
                    log(f"first image batch: {first_image_batch}")
                plen = int(prompt_inputs["input_ids"].shape[1])
                gen_kwargs: dict[str, Any] = {
                    "max_new_tokens": int(args.max_new_tokens),
                    "do_sample": True,
                    "temperature": float(args.temperature),
                    "top_p": float(args.top_p),
                    "use_cache": True,
                }
                if eos_id is not None:
                    gen_kwargs["eos_token_id"] = eos_id
                    gen_kwargs["pad_token_id"] = pad_id
                generated = model.generate(
                    **prompt_inputs,
                    return_dict_in_generate=True,
                    output_scores=False,
                    **gen_kwargs,
                )
                completion_ids = generated.sequences[:, plen:]
                if completion_ids.shape[1] == 0:
                    completion_ids = torch.full((1, 1), pad_id or 0, dtype=torch.long, device=device)
                raw_text = processor.batch_decode(completion_ids.detach().cpu(), skip_special_tokens=True)[0].strip()
                # One optimizer step is taken per collected batch, so the policy
                # is unchanged during grpo_update; its on-policy log-probs are
                # computed there (ratio=1) instead of a redundant forward pass.
                old_lp = None
                ref_lp = None
                if float(args.kl_coef) > 0.0:
                    model.eval()
                    with torch.no_grad():
                        with model.disable_adapter():
                            ref_lp = forward_logprobs(
                                model, prompt_inputs, completion_ids, response_only=getattr(args, "response_only_logits", False)
                            ).detach().cpu()
            action = parse_model_action(raw_text, tuple(obs["screen_size"]), compact=args.compact)
            parse_ok = action is not None
            if action is None:
                action = {"type": "__invalid_model_output__"}
            obs_next, reward, done, info = await env.step(action)
            steps.append(
                {
                    "record": record,
                    "completion_ids": completion_ids.detach().cpu(),
                    "old_logprobs": old_lp,
                    "ref_logprobs": ref_lp,
                    "raw_text": raw_text,
                    "parse_ok": parse_ok,
                    "action": action,
                    "reward": round(float(reward), 6),
                    "done": bool(done),
                    "info": info,
                }
            )
            prev_rel = image_rel
            obs = obs_next
        success, progress, detail = verify_desktop(task_copy, env.desktop)
        total_reward = round(sum(float(s["reward"]) for s in steps), 6)
        rewards.append(total_reward)
        rollouts.append(
            {
                "rollout_id": f"{task_copy.task_id}-g{gi}",
                "task_id": task_copy.task_id,
                "task": task_copy.instruction,
                "category": task_copy.category,
                "group_index": gi,
                "steps": steps,
                "steps_count": len(steps),
                "total_reward": total_reward,
                "success": bool(success),
                "progress": round(float(progress), 4),
                "detail": detail,
            }
        )
    advantages = group_advantages(rewards, eps=float(args.adv_eps))
    model.config.use_cache = prev_use_cache
    if had_gc and hasattr(base_model, "gradient_checkpointing_enable"):
        if getattr(args, "load_in_4bit", False):
            base_model.gradient_checkpointing_enable()
        else:
            base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return rollouts, rewards, advantages


def grpo_update(
    *,
    rollouts: list[tuple[dict[str, Any], float]],
    model: Any,
    processor: Any,
    optimizer: Any,
    scheduler: Any,
    scaler: Any,
    args: argparse.Namespace,
    work_dir: Path,
    device: Any,
    dtype: Any,
) -> dict[str, Any]:
    """One GRPO optimizer step over collected rollout turns (gradient accumulation)."""
    turns: list[tuple[float, dict[str, Any]]] = []
    sampled = parsed = 0
    for rollout, advantage in rollouts:
        for step in rollout["steps"]:
            sampled += 1
            parsed += bool(step.get("parse_ok"))
            if abs(float(advantage)) > 1e-8 or args.smoke_force_update:
                turns.append((float(advantage), step))
    stats: dict[str, Any] = {
        "turns": len(turns),
        "valid_turns": 0,
        "nonfinite_turns": 0,
        "updated": False,
        "loss": 0.0,
        "policy_loss": 0.0,
        "kl": 0.0,
        "ratio_mean": 1.0,
        "clip_fraction": 0.0,
        "parse_rate": round(parsed / max(1, sampled), 4),
    }
    if not turns:
        stats["skip_reason"] = "no_active_turns"
        return stats
    model.train()
    optimizer.zero_grad(set_to_none=True)
    totals = torch.zeros(5, device=device, dtype=torch.float32)
    valid = 0
    for advantage, step in turns:
        completion_ids = step["completion_ids"].to(device)
        prompt_inputs = encode_prompt(
            processor, step["record"], work_dir, compact=args.compact, device=device, dtype=dtype
        )
        new_lp = forward_logprobs(
            model, prompt_inputs, completion_ids, response_only=getattr(args, "response_only_logits", False)
        )
        old_raw = step.get("old_logprobs")
        old_lp = new_lp.detach() if old_raw is None else old_raw.to(device)
        # Numerical stability: clamp log-ratio before exponentiation.
        log_ratio = torch.clamp(new_lp - old_lp, min=-20.0, max=20.0)
        ratio = torch.exp(log_ratio)
        adv = torch.tensor(float(advantage), dtype=ratio.dtype, device=device)
        surr1 = ratio * adv
        surr2 = torch.clamp(ratio, 1.0 - float(args.clip_eps), 1.0 + float(args.clip_eps)) * adv
        policy_loss = -torch.minimum(surr1, surr2).mean()
        loss = policy_loss
        kl_value = torch.zeros((), dtype=ratio.dtype, device=device)
        if float(args.kl_coef) > 0.0 and step.get("ref_logprobs") is not None:
            ref_lp = step["ref_logprobs"].to(device)
            # k3 unbiased-ish KL estimator: exp(ref-new) - (ref-new) - 1
            diff = torch.clamp(ref_lp - new_lp, min=-20.0, max=20.0)
            kl_value = (torch.exp(diff) - diff - 1.0).mean()
            loss = loss + float(args.kl_coef) * kl_value
        if not torch.isfinite(loss):
            log(f"warn: non-finite GRPO loss at task {step['record'].get('task')!r}, skipping turn")
            del new_lp, ratio, surr1, surr2, policy_loss, loss, kl_value, prompt_inputs
            continue
        scaled = loss / float(len(turns))
        if scaler is not None:
            scaler.scale(scaled).backward()
        else:
            scaled.backward()
        valid += 1
        with torch.no_grad():
            clipped = (ratio < 1.0 - args.clip_eps) | (ratio > 1.0 + args.clip_eps)
            totals += torch.stack((loss, policy_loss, kl_value, ratio.mean(), clipped.float().mean()))
        del new_lp, ratio, surr1, surr2, policy_loss, loss, kl_value, prompt_inputs

    stats["valid_turns"] = valid
    stats["nonfinite_turns"] = len(turns) - valid
    if valid:
        metrics = ("loss", "policy_loss", "kl", "ratio_mean", "clip_fraction")
        stats.update({k: round(v, 6) for k, v in zip(metrics, (totals / valid).tolist())})
    used_lr = float(optimizer.param_groups[0]["lr"]) if optimizer.param_groups else 0.0
    reason = apply_gradients(optimizer, scheduler, scaler, valid=valid, divisor=len(turns))
    model.eval()
    stats["lr"] = used_lr
    stats["updated"] = reason is None
    if reason:
        stats["skip_reason"] = reason
    return stats


@contextmanager
def rollout_directory(directory: str, *, keep: bool) -> Iterator[Path]:
    """Only remove scratch space created for this invocation."""
    parent = Path(directory) if directory else None
    if parent is not None:
        parent.mkdir(parents=True, exist_ok=True)
    if keep:
        yield parent if parent is not None else Path(tempfile.mkdtemp(prefix="openskydive_grpo_"))
    else:
        with tempfile.TemporaryDirectory(prefix="openskydive_grpo_", dir=parent) as scratch:
            yield Path(scratch)


async def train(args: argparse.Namespace) -> int:
    if _IMPORT_ERROR is not None:
        fail(f"training dependencies are missing (torch/peft/transformers): {_IMPORT_ERROR}")
        return 2
    if not torch.cuda.is_available():
        fail("CUDA is not available in this environment")
        return 2
    if args.load_in_4bit and args.init_adapter:
        fail("--init-adapter with --load-in-4bit is not supported; merge the SFT adapter first")
        return 2
    if args.group_size < 2:
        fail("--group-size must be >= 2 for GRPO group-relative advantages")
        return 2
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]

    tasks = load_tasks(
        Path(args.tasks) if args.tasks else None,
        n_tasks=args.n_tasks,
        seed=args.seed,
        max_episode_steps=args.max_episode_steps,
    )
    if not tasks:
        fail("no RL tasks available")
        return 2
    with rollout_directory(args.work_dir, keep=args.keep_work_dir) as work_dir, ExitStack() as cleanup:
        return await _train(args, tasks, work_dir, device, dtype, cleanup)


async def _train(
    args: argparse.Namespace, tasks: list[EnvTask], work_dir: Path, device: Any, dtype: Any, cleanup: ExitStack
) -> int:
    (work_dir / "images").mkdir(parents=True, exist_ok=True)
    image_cache: dict[str, str] = {}

    log(f"GPU: {torch.cuda.get_device_name(0)} · {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB · dtype {args.dtype}")
    log(f"tasks={len(tasks)} group={args.group_size} tasks/iter={args.tasks_per_iter} iters={args.iterations} compact={args.compact} kl={args.kl_coef}")

    processor = Qwen2_5OmniProcessor.from_pretrained(args.model)
    configure_image_pixels(processor, args.image_max_pixels)
    first_image_batch: dict[str, Any] = {}

    log(f"loading thinker model: {args.model} ({args.dtype}{', 4-bit' if args.load_in_4bit else ''})")
    if args.load_in_4bit:
        from peft import prepare_model_for_kbit_training
        from transformers import BitsAndBytesConfig

        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
        model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
            args.model,
            quantization_config=quant_config,
            torch_dtype=dtype,
            attn_implementation="sdpa",
            device_map={"": 0},
            low_cpu_mem_usage=True,
        )
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
            args.model,
            torch_dtype=dtype,
            attn_implementation="sdpa",
            low_cpu_mem_usage=True,
        )
    if args.init_adapter:
        log(f"merging SFT adapter into base before GRPO LoRA: {args.init_adapter}")
        model = PeftModel.from_pretrained(model, args.init_adapter)
        model = model.merge_and_unload()
    model.config.use_cache = False
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        **lora_targets(),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    base = model.get_base_model()
    if args.load_in_4bit:
        base.enable_input_require_grads()
    else:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()
        model.to(device)
    branches = trainable_by_branch(model)
    trainable = sum(branches.values())
    log(f"trainable parameters by branch: {branches}")
    total_params = sum(p.numel() for p in model.parameters())
    log(f"trainable params: {trainable:,} / {total_params:,} ({100 * trainable / total_params:.3f}%)")

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    scheduler = build_cosine_scheduler(optimizer, total_steps=max(1, int(args.iterations)))
    scaler = torch.amp.GradScaler("cuda") if args.dtype == "fp16" else None
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = Path(args.results)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "grpo_log.jsonl"
    log_path.write_text("", encoding="utf-8")
    sampler = AdaptiveTaskSampler(
        tasks,
        seed=args.seed,
        strategy=getattr(args, "sampler", "adaptive"),
        focus="balanced",
    )
    monitor: LiveTrainingMonitor | None = None
    if getattr(args, "monitor", True):
        monitor = LiveTrainingMonitor(
            status_path=out_dir / "monitor_status.json",
            alerts_path=out_dir / "monitor_alerts.jsonl",
            control_path=out_dir / "monitor_control.json",
            interval=float(getattr(args, "monitor_interval", 1.0)),
        )
        monitor.start()
        # Also close the monitor on failures during sampling or checkpoint export.
        cleanup.callback(monitor.stop_if_running)
        log(f"live monitor thread started -> {out_dir / 'monitor_status.json'}")

    all_rewards: list[float] = []
    all_success: list[bool] = []
    iteration_rows: list[dict[str, Any]] = []
    saved_checkpoints: list[str] = []
    global_turns = optimizer_steps = 0
    start = time.time()

    base_temperature = float(args.temperature)
    for iteration in range(int(args.iterations)):
        control = monitor.control() if monitor is not None else {}
        if control.get("sampler_focus"):
            sampler.set_focus(str(control["sampler_focus"]))
        effective_temperature = min(1.4, max(0.2, base_temperature * (1.0 + float(control.get("temperature_boost", 0.0) or 0.0))))
        iter_args = argparse.Namespace(**vars(args))
        iter_args.temperature = effective_temperature
        selected = sampler.select(int(args.tasks_per_iter), iteration=iteration)
        batch_indices = [idx for idx, _ in selected]
        selected_ids = [task.task_id for _, task in selected]
        rollout_adv_pairs: list[tuple[dict[str, Any], float]] = []
        iter_rewards: list[float] = []
        iter_success = 0
        iter_rollouts = 0
        task_stats: list[dict[str, Any]] = []
        for idx, task in selected:
            rollouts, rewards, advantages = await collect_group(
                task=task,
                group_size=args.group_size,
                model=model,
                processor=processor,
                args=iter_args,
                work_dir=work_dir,
                image_cache=image_cache,
                device=device,
                dtype=dtype,
                seed=args.seed + iteration * 1009 + idx,
                first_image_batch=first_image_batch,
            )
            task_successes = [bool(r["success"]) for r in rollouts]
            sampler.update(task.task_id, rewards, task_successes, iteration=iteration)
            mean_r = sum(rewards) / max(1, len(rewards))
            std_r = math.sqrt(sum((r - mean_r) ** 2 for r in rewards) / max(1, len(rewards)))
            task_stats.append(
                {
                    "task_id": task.task_id,
                    "category": task.category,
                    "task_fingerprint": task_fingerprint(task),
                    "successes": task_successes,
                    "progress": [r["progress"] for r in rollouts],
                    "steps": [r["steps_count"] for r in rollouts],
                    "rewards": [round(float(r), 4) for r in rewards],
                    "success_rate": round(sum(task_successes) / max(1, len(task_successes)), 4),
                    "reward_mean": round(mean_r, 4),
                    "reward_std": round(std_r, 4),
                    "advantages": [round(float(a), 4) for a in advantages],
                    "status": sampler.status(task.task_id),
                }
            )
            iter_rewards.extend(rewards)
            all_rewards.extend(rewards)
            iter_success += sum(1 for r in rollouts if r["success"])
            iter_rollouts += len(rollouts)
            all_success.extend(bool(r["success"]) for r in rollouts)
            for rollout, advantage in zip(rollouts, advantages):
                rollout_adv_pairs.append((rollout, float(advantage)))
        try:
            stats = grpo_update(
                rollouts=rollout_adv_pairs,
                model=model,
                processor=processor,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                args=iter_args,
                work_dir=work_dir,
                device=device,
                dtype=dtype,
            )
        except torch.cuda.OutOfMemoryError:
            log("CUDA out of memory during GRPO update — clearing cache and returning")
            if monitor is not None:
                monitor.stop_without_finish(error="CUDA out of memory during GRPO update")
            torch.cuda.empty_cache()
            return 3
        if stats["updated"]:
            optimizer_steps += 1
            global_turns += stats["valid_turns"]
        else:
            log(f"skipping optimizer and scheduler: {stats['skip_reason']}")
        el = time.time() - start
        row = {
            "iteration": iteration + 1,
            "tasks": len(batch_indices),
            "rollouts": iter_rollouts,
            "successes": iter_success,
            "success_rate": round(iter_success / max(1, iter_rollouts), 4),
            "mean_reward": round(sum(iter_rewards) / max(1, len(iter_rewards)), 4),
            "reward_std": round(
                math.sqrt(
                    sum((r - sum(iter_rewards) / max(1, len(iter_rewards))) ** 2 for r in iter_rewards)
                    / max(1, len(iter_rewards))
                ),
                4,
            ),
            "grpo": stats,
            "lr": stats.get("lr"),
            "elapsed_s": round(el, 1),
            "max_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            "temperature": round(effective_temperature, 3),
            "control": control,
            "task_stats": task_stats,
            "selected_task_ids": selected_ids,
        }
        sampler_snapshot = sampler.summary()
        row["sampler"] = {
            "strategy": sampler.strategy,
            "focus": sampler.focus,
            "status_counts": sampler_snapshot["status_counts"],
            "selected": selected_ids,
        }
        iteration_rows.append(row)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        log(
            f"grpo iter {iteration + 1}/{args.iterations} "
            f"succ={row['success_rate']:.2f} reward={row['mean_reward']:.3f}±{row['reward_std']:.3f} "
            f"turns={stats.get('turns', 0)} loss={stats.get('loss', 0):.4f} ratio={stats.get('ratio_mean', 1):.3f} "
            f"kl={stats.get('kl', 0):.4f} lr={stats.get('lr', args.lr):.2e} temp={effective_temperature:.2f} "
            f"elapsed={row['elapsed_s']:.0f}s vram={row['max_vram_gb']:.1f}GB"
        )
        if monitor is not None:
            live = monitor.publish(row)
            if live.get("alerts"):
                log(f"monitor alerts: {', '.join(a['code'] for a in live['alerts'])}; control={live.get('control')}")
            if live.get("recommendations"):
                log(f"monitor recommends: {'; '.join(live['recommendations'])}")
        if optimizer_steps and args.save_every and (iteration + 1) % args.save_every == 0 and iteration + 1 < args.iterations:
            ckpt_dir = out_dir / f"iter_{iteration + 1}"
            save_adapter(model, processor, ckpt_dir, image_max_pixels=args.image_max_pixels,
                         requires_init_adapter=bool(args.init_adapter))
            saved_checkpoints.append(str(ckpt_dir))
            log(f"saved intermediate GRPO checkpoint -> {ckpt_dir}")

    sampler_summary = sampler.summary()
    (out_dir / "sampler_summary.json").write_text(
        json.dumps(sampler_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if optimizer_steps:
        log(f"saving GRPO LoRA adapter -> {out_dir}")
        save_adapter(model, processor, out_dir, image_max_pixels=args.image_max_pixels,
                     requires_init_adapter=bool(args.init_adapter))
    else:
        fail("no optimizer updates, adapter was not saved")
    if monitor is not None:
        if optimizer_steps:
            monitor.stop_monitoring()
        else:
            monitor.stop_without_finish(error="no optimizer updates")
    groups = [group for row in iteration_rows for group in row["task_stats"]]
    fingerprints = sorted({group["task_fingerprint"] for group in groups})
    summary = {
        "status": "ok" if optimizer_steps else "no_updates",
        "stage": "grpo",
        "method": "deepseek-grpo",
        "base_model": args.model,
        "init_adapter": args.init_adapter or None,
        "tasks": len(tasks),
        "seed": args.seed,
        "max_episode_steps": args.max_episode_steps,
        "lr": args.lr,
        "top_p": args.top_p,
        "adv_eps": args.adv_eps,
        "unique_sampled_tasks": len(fingerprints),
        "sampled_task_fingerprints": fingerprints,
        "all_failed_groups": sum(not any(g["successes"]) for g in groups),
        "mixed_success_groups": sum(any(g["successes"]) and not all(g["successes"]) for g in groups),
        "positive_advantages": sum(a > 0 for g in groups for a in g["advantages"]),
        "positive_advantages_in_all_failed_groups": sum(
            a > 0 for g in groups if not any(g["successes"]) for a in g["advantages"]
        ),
        "group_size": args.group_size,
        "tasks_per_iter": args.tasks_per_iter,
        "iterations": args.iterations,
        "compact": bool(args.compact),
        "dtype": args.dtype,
        "load_in_4bit": bool(args.load_in_4bit),
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "clip_eps": args.clip_eps,
        "kl_coef": args.kl_coef,
        "response_only_logits": args.response_only_logits,
        "temperature": args.temperature,
        "max_new_tokens": args.max_new_tokens,
        "image_max_pixels": args.image_max_pixels,
        "first_image_batch": first_image_batch,
        "optimizer_steps": optimizer_steps,
        "update_turns": global_turns,
        "rollouts": len(all_success),
        "successes": sum(1 for x in all_success if x),
        "success_rate": round(sum(1 for x in all_success if x) / max(1, len(all_success)), 4),
        "mean_reward": round(sum(all_rewards) / max(1, len(all_rewards)), 4),
        "trainable_params": trainable,
        "trainable_by_branch": branches,
        "total_params": total_params,
        "iterations_log": iteration_rows,
        "elapsed_s": round(time.time() - start, 1),
        "max_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "output_dir": str(out_dir),
        "checkpoints": saved_checkpoints,
        "work_dir": str(work_dir),
        "sampler": {
            "strategy": sampler.strategy,
            "focus": sampler.focus,
            "status_counts": sampler_summary["status_counts"],
            "category_counts": sampler_summary["category_counts"],
            "task_stats": sampler_summary["task_stats"],
        },
        "monitor": monitor.summary() if monitor is not None else None,
    }
    results_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    log(json.dumps({k: v for k, v in summary.items() if k != "iterations_log"}, ensure_ascii=False))
    return 0 if optimizer_steps else 4


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="Qwen/Qwen2.5-Omni-3B")
    parser.add_argument("--init-adapter", default="", help="SFT LoRA adapter to merge into base before GRPO")
    parser.add_argument("--tasks", default="", help="RL task JSONL from rl_env.py (empty = generate synthetic tasks)")
    parser.add_argument("--n-tasks", type=int, default=64)
    parser.add_argument("--group-size", type=int, default=4, help="G rollouts per task for group-relative advantages")
    parser.add_argument("--tasks-per-iter", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=4)
    parser.add_argument("--max-episode-steps", type=int, default=6)
    parser.add_argument("--compact", action="store_true", help="Generate/score compact command DSL (otherwise JSON)")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-new-tokens", type=int, help="Default: 16 for compact commands, 128 for JSON")
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--kl-coef", type=float, default=0.04)
    parser.add_argument("--response-only-logits", action="store_true",
                        help="Restrict policy and reference vocabulary projections to the completion")
    parser.add_argument("--adv-eps", type=float, default=1e-4)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--image-max-pixels", type=int, default=65536)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--work-dir", default="", help="Parent for per-run scratch space, or image root with --keep-work-dir")
    parser.add_argument("--keep-work-dir", action="store_true", help="Keep rollout images after training")
    parser.add_argument("--save-every", type=int, default=0, help="Save intermediate LoRA checkpoints every N iterations (0 = final only)")
    parser.add_argument("--sampler", choices=["adaptive", "round_robin", "random"], default="adaptive",
                        help="Task sampler: adaptive learning-zone sampler, round_robin, or legacy random")
    parser.add_argument("--monitor", action=argparse.BooleanOptionalAction, default=True,
                        help="Run the concurrent live training monitor thread (default: enabled)")
    parser.add_argument("--monitor-interval", type=float, default=1.0,
                        help="Seconds between live monitor thread health checks")
    parser.add_argument("--output", default=str(TRAINING_DIR / "outputs" / "qwen25-omni-3b-grpo"))
    parser.add_argument("--results", default=str(TRAINING_DIR / "results" / "grpo_train_summary.json"))
    parser.add_argument(
        "--smoke-force-update",
        action="store_true",
        help="Validation-only: update turns even when all group advantages are zero",
    )
    args = parser.parse_args(argv)
    if args.max_new_tokens is None:
        args.max_new_tokens = 16 if args.compact else 128
    if args.save_every < 0:
        parser.error("--save-every must be non-negative")
    if min(args.iterations, args.tasks_per_iter, args.max_episode_steps, args.max_new_tokens) < 1:
        parser.error("iterations, tasks per iteration, episode steps and token budget must be positive")
    if not all(math.isfinite(v) and v > 0 for v in (args.lr, args.temperature, args.top_p)) or args.top_p > 1:
        parser.error("lr and temperature must be finite and positive, top-p must be in (0, 1]")
    if not all(math.isfinite(v) and v >= 0 for v in (args.clip_eps, args.kl_coef, args.adv_eps)):
        parser.error("clip-eps, kl-coef and adv-eps must be finite and non-negative")
    return asyncio.run(train(args))


if __name__ == "__main__":
    raise SystemExit(main())
