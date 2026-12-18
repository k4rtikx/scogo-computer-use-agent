"""LoRA SFT for an open omni model on OpenSkydive virtual-desktop trajectories.

Tested target: Qwen/Qwen2.5-Omni-3B (Thinker: image + audio + text -> text).
Runs on a single 16 GB GPU with bf16 + LoRA + gradient checkpointing.

Example (from repository root, inside the training venv):

    python training/train_lora.py \
        --data training/data/virtual \
        --model Qwen/Qwen2.5-Omni-3B \
        --output training/outputs/qwen25-omni-3b-lora \
        --epochs 3 --grad-accum 8 --lr 1e-4
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any, NamedTuple

# Windows has no triton; transformers' optional Hub-kernel path (liger-kernels)
# fails to import there, so disable it unless the caller explicitly configured it.
if sys.platform == "win32":
    os.environ.setdefault("USE_HUB_KERNELS", "NO")

# Allow running from repository root or training/.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from adapter_metadata import save_adapter  # noqa: E402
from check_dataset import exclude_eval_tasks  # noqa: E402
from omni_common import apply_hybrid_swa_config, build_messages, load_jsonl, without_grounding_label  # noqa: E402
from omni_lora import add_tower_options, lora_targets, trainable_by_branch, vision_attention_params  # noqa: E402
from omni_response import response_loss  # noqa: E402
from optimizer_step import apply_gradients, build_cosine_scheduler  # noqa: E402
from openskydive.omni_images import configure_image_pixels, image_grid_info, omit_audio_tower  # noqa: E402

# Heavy training dependencies are optional at import time so `--help` works in a
# base install; `main()` reports a clear install hint if they are missing.
_IMPORT_ERROR: Exception | None = None
try:
    import torch  # noqa: E402
    from peft import LoraConfig, get_peft_model  # noqa: E402
    from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerConfig, Qwen2_5OmniThinkerForConditionalGeneration  # noqa: E402
except Exception as _exc:  # noqa: BLE001
    torch = None  # type: ignore[assignment]
    _IMPORT_ERROR = _exc


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class TrainingRows(NamedTuple):
    rows: list[dict[str, Any]]
    lines: list[int]
    available: int
    excluded_overlap: int
    sha256: str


def load_training_rows(
    data_dir: Path, *, check_overlap: bool, include_chunks: bool, max_records: int,
) -> TrainingRows:
    """Keep physical line numbers through trajectory filtering and truncation."""
    digest = hashlib.sha256()
    rows, lines = [], []
    with (data_dir / "train.jsonl").open("rb") as stream:
        for number, raw in enumerate(stream, 1):
            digest.update(raw)
            if raw.strip():
                rows.append(json.loads(raw.decode("utf-8")))
                lines.append(number)
    available = len(rows)
    excluded = 0
    if check_overlap:
        kept = exclude_eval_tasks(rows, load_jsonl(data_dir / "eval.jsonl"), data_dir)
        excluded = len(rows) - len(kept)
        if excluded:
            # The filter retains the original dicts. IDs can be missing or repeated.
            positions = {id(row): line for row, line in zip(rows, lines)}
            lines = [positions[id(row)] for row in kept]
            rows = kept
    if not include_chunks:
        indices = [i for i, row in enumerate(rows) if row.get("target_kind", "single") == "single"]
        rows = [rows[i] for i in indices]
        lines = [lines[i] for i in indices]
    if max_records:
        rows, lines = rows[:max_records], lines[:max_records]
    return TrainingRows(rows, lines, available, excluded, digest.hexdigest())


def encode_conversation(processor, messages: list[dict[str, Any]], *, add_generation_prompt: bool) -> dict[str, Any]:
    enc = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=add_generation_prompt,
        return_dict=True,
        return_tensors="pt",
    )
    return {k: v for k, v in enc.items()}


def encode_sample(record: dict[str, Any], data_dir: Path, processor, *, compact: bool = False, compact_thought: bool = False, drop_click_labels: bool = False) -> dict[str, Any]:
    prompt = encode_conversation(
        processor,
        build_messages(record, data_dir, include_target=False, compact=compact, compact_thought=compact_thought, drop_click_labels=drop_click_labels),
        add_generation_prompt=True,
    )
    full = encode_conversation(
        processor,
        build_messages(record, data_dir, include_target=True, compact=compact, compact_thought=compact_thought, drop_click_labels=drop_click_labels),
        add_generation_prompt=False,
    )
    prompt_ids = prompt["input_ids"]
    full_ids = full["input_ids"]
    plen = int(prompt_ids.shape[1])
    # Media placeholders expand identically in both encodings, so the prompt must be a prefix.
    if not torch.equal(full_ids[:, :plen], prompt_ids):
        raise ValueError(f"prompt prefix mismatch for {record.get('id')}: check the chat template and media")
    if full_ids.shape[1] == plen:
        raise ValueError(f"no supervised response tokens for {record.get('id')}")
    labels = full_ids.clone()
    labels[:, :plen] = -100
    out = dict(full)
    out["labels"] = labels
    # Drop keys the thinker does not consume.
    for key in ("token_type_ids",):
        out.pop(key, None)
    return out


def move_batch(batch: dict[str, Any], device: torch.device, dtype: torch.dtype) -> dict[str, Any]:
    moved = {}
    for k, v in batch.items():
        if not torch.is_tensor(v):
            continue
        if v.is_floating_point():
            moved[k] = v.to(device=device, dtype=dtype)
        else:
            moved[k] = v.to(device=device)
    return moved


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-Omni-3B")
    parser.add_argument("--data", default=str(Path(__file__).resolve().parent / "data" / "virtual"))
    parser.add_argument("--output", default=str(Path(__file__).resolve().parent / "outputs" / "qwen25-omni-3b-lora"))
    parser.add_argument("--results", default=str(Path(__file__).resolve().parent / "results" / "lora_train_summary.json"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--max-records", type=int, default=0)
    parser.add_argument(
        "--allow-eval-overlap", action="store_true",
        help="Reproduce a legacy run without excluding training tasks that share an eval ID or input.",
    )
    parser.add_argument("--encoding-cache-size", type=int, default=128,
                        help="Maximum CPU-encoded records cached across epochs (0 disables caching)")
    parser.add_argument("--include-chunks", action="store_true", help="Also train on target_kind=chunk (batched 2-action) records")
    parser.add_argument("--stage", choices=["midtrain", "sft", "rft"], default="sft", help="Training stage metadata (midtrain / sft / rft)")
    parser.add_argument("--reward-weighting", action="store_true", help="Weight each RL-rollout record loss by rl_total_reward (RFT / rejection-sampling post-training)")
    labels = parser.add_mutually_exclusive_group()
    labels.add_argument("--drop-click-labels", action="store_true", help="Omit click labels from all training targets, including chunks")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=0, help="Optional hard limit on optimizer steps (for quick smoke runs)")
    parser.add_argument("--save-every", type=int, default=0, help="Save intermediate LoRA checkpoints every N optimizer steps (0 = final only)")
    parser.add_argument("--image-max-pixels", type=int, default=0, help="Optional cap on image pixels to save VRAM (e.g. 512*512)")
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16", help="Model/compute dtype (use fp16 on T4 GPUs without bf16)")
    parser.add_argument("--load-in-4bit", action="store_true", help="QLoRA: load base weights in 4-bit NF4 (needed for ~7B–11B omni models on 16 GB GPUs)")
    add_tower_options(parser)
    parser.add_argument("--response-only-logits", action="store_true",
                        help="Project only the causal states that predict the supervised response")
    parser.add_argument("--omit-audio-tower", action="store_true",
                        help="For non-quantized text + image SFT only, skip moving unused audio weights to the GPU")
    parser.add_argument("--compact", action="store_true", help="Train the low-latency compact command DSL target instead of verbose JSON")
    parser.add_argument("--compact-thought", action="store_true", help="With --compact, prepend one short 'think:' line to targets")
    labels.add_argument("--drop-grounding-labels", action="store_true",
                        help="With --compact, omit the label from boxed single-click answers while retaining the instruction")
    parser.add_argument("--swa-window", type=int, default=0, help="Hybrid sliding-window attention: window size (0 = model default full attention)")
    parser.add_argument("--swa-global-every", type=int, default=6, help="With --swa-window: one full-attention layer every N+1 layers (MiMo-style periodic global)")
    args = parser.parse_args()
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("--lr must be finite and positive")
    if args.compact_thought and not args.compact:
        parser.error("--compact-thought requires --compact")
    if args.save_every < 0:
        parser.error("--save-every must be non-negative")
    if args.encoding_cache_size < 0:
        parser.error("--encoding-cache-size must be non-negative")
    if args.drop_grounding_labels and not args.compact:
        parser.error("--drop-grounding-labels requires --compact")
    if args.omit_audio_tower and (args.load_in_4bit or args.tower_lora == "both"):
        parser.error("--omit-audio-tower is incompatible with 4-bit loading and audio adapters")
    if args.grad_accum < 1 or args.epochs < 1 or args.max_steps < 0 or args.max_records < 0:
        parser.error("epochs and grad-accum must be positive, steps and record limits non-negative")
    if _IMPORT_ERROR is not None:
        print(
            "error: training dependencies are missing (torch/peft/transformers). "
            "Install them first, e.g. `pip install torch transformers peft accelerate qwen-omni-utils soundfile`. "
            f"Details: {_IMPORT_ERROR}",
            file=sys.stderr,
        )
        return 2

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if not torch.cuda.is_available():
        log("ERROR: CUDA is not available in this environment")
        return 2
    device = torch.device("cuda")
    compute_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    log(f"GPU: {torch.cuda.get_device_name(0)} · {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB · torch {torch.__version__} · dtype {args.dtype}")

    data_dir = Path(args.data)
    eval_path = data_dir / "eval.jsonl"
    overlap_checked = eval_path.is_file() and not args.allow_eval_overlap
    selection = load_training_rows(
        data_dir, check_overlap=overlap_checked, include_chunks=args.include_chunks, max_records=args.max_records,
    )
    train = selection.rows
    if selection.excluded_overlap:
        log(f"Excluded {selection.excluded_overlap} records from training tasks overlapping eval, before sampling")
    elif args.allow_eval_overlap:
        log("WARNING: evaluation overlap filtering disabled for this run")
    if not train:
        log(f"ERROR: no training records after filtering {data_dir / 'train.jsonl'}")
        return 2
    if args.omit_audio_tower and any(row.get("audio") for row in train):
        parser.error("--omit-audio-tower cannot be used with audio training records")
    dropped_labels = 0
    if args.drop_grounding_labels:
        for i, record in enumerate(train):
            train[i] = without_grounding_label(record)
            dropped_labels += train[i] is not record
        log(f"compact grounding ablation: dropped {dropped_labels} answer labels")
    chunk_n = sum(1 for r in train if r.get("target_kind") == "chunk")
    prev_n = sum(1 for r in train if r.get("prev_image"))
    sample_weights: list[float] = [1.0] * len(train)
    if args.reward_weighting:
        raw_weights = []
        for r in train:
            reward = r.get("rl_total_reward", r.get("reward"))
            if reward is None:
                reward = 1.0 if r.get("rl_success", True) else 0.0
            if not math.isfinite(float(reward)):
                raise ValueError(f"non-finite reward for {r.get('id')}")
            raw_weights.append(max(0.05, min(5.0, float(reward))))
        mean_w = sum(raw_weights) / max(1, len(raw_weights))
        sample_weights = [w / mean_w if mean_w > 0 else 1.0 for w in raw_weights]
        log(f"reward weighting: min={min(sample_weights):.3f} max={max(sample_weights):.3f} mean=1.000")
    log(f"train records: {len(train)} (available {selection.available}, chunks={chunk_n}, prev_frame={prev_n}, stage={args.stage})")

    log(f"loading processor: {args.model}")
    processor = Qwen2_5OmniProcessor.from_pretrained(args.model)
    configure_image_pixels(processor, args.image_max_pixels)
    first_image_batch: dict[str, Any] = {}

    log(f"output format: {'compact' + ('+thought' if args.compact_thought else '') if args.compact else 'json'}")
    # Full multimodal tensors can be much larger than their on-disk JPEGs.
    # Encode in seeded training order so short runs never process unused rows.
    @lru_cache(maxsize=args.encoding_cache_size if args.epochs > 1 else 0)
    def encoded_sample(index: int) -> dict[str, Any]:
        sample = encode_sample(
            train[index], data_dir, processor, compact=args.compact,
            compact_thought=args.compact_thought, drop_click_labels=args.drop_click_labels,
        )
        if not first_image_batch:
            first_image_batch.update(image_grid_info(processor, sample))
            log(f"first image batch: {first_image_batch}")
        return sample

    log(f"loading thinker model: {args.model} ({args.dtype}, sdpa{', 4-bit QLoRA' if args.load_in_4bit else ''})")
    model_config = None
    swa_info: dict[str, Any] = {}
    if args.swa_window:
        model_config = Qwen2_5OmniThinkerConfig.from_pretrained(args.model)
        swa_info = apply_hybrid_swa_config(model_config, args.swa_window, args.swa_global_every)
        log(f"hybrid SWA config: {swa_info}")
    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig
        from peft import prepare_model_for_kbit_training

        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
            args.model,
            config=model_config,
            quantization_config=quant_config,
            torch_dtype=compute_dtype,
            attn_implementation="sdpa",
            device_map={"": 0},
            low_cpu_mem_usage=True,
        )
        # Frozen patch embeddings supply no gradient-bearing inputs to the
        # first vision block. Use non-reentrant checkpointing for tower LoRA.
        checkpoint_kwargs = {} if args.tower_lora == "none" else {"use_reentrant": False}
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=True, gradient_checkpointing_kwargs=checkpoint_kwargs
        )
    else:
        model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
            args.model,
            config=model_config,
            torch_dtype=compute_dtype,
            attn_implementation="sdpa",
            low_cpu_mem_usage=True,
        )
    omitted_audio_bytes = omit_audio_tower(model) if args.omit_audio_tower else 0
    if omitted_audio_bytes:
        log(f"omitted unused audio tower from the training copy ({omitted_audio_bytes / 2**20:.1f} MiB)")
    model.config.use_cache = False

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        **lora_targets(args.tower_lora),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    base = model.get_base_model()
    if args.load_in_4bit:
        # prepare_model_for_kbit_training already enabled checkpointing / frozen base weights;
        # inputs still need requires_grad for checkpointed gradients through embeddings.
        base.enable_input_require_grads()
    else:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()
        model.to(device)
    model.train()
    branches = trainable_by_branch(model, args.tower_lora)
    attention_params = vision_attention_params(model)
    trainable = sum(branches.values())
    log(f"trainable parameters by branch: {branches}")
    log(f"trainable visual attention parameters (included in vision): {attention_params:,}")
    total_params = sum(p.numel() for p in model.parameters())
    log(f"trainable params: {trainable:,} / {total_params:,} ({100 * trainable / total_params:.3f}%)")

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    steps_per_epoch = math.ceil(len(train) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    scheduler = build_cosine_scheduler(optimizer, total_steps=total_steps)
    scaler = None
    if args.dtype == "fp16":
        try:
            scaler = torch.amp.GradScaler("cuda")
        except Exception:  # noqa: BLE001
            scaler = torch.cuda.amp.GradScaler()
        log("fp16 training: GradScaler enabled")

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = Path(args.results)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train_log.jsonl"
    log_path.write_text("", encoding="utf-8")

    losses: list[float] = []
    applied_lines: set[int] = set()
    applied_by_source: Counter[str] = Counter()
    checkpoints: list[str] = []
    global_step = 0
    skipped_updates = 0
    first_loss = last_loss = None
    optimizer.zero_grad(set_to_none=True)
    start = time.time()
    log(f"training: epochs={args.epochs} grad_accum={args.grad_accum} lr={args.lr} planned_opt_steps={total_steps}")
    for epoch in range(args.epochs):
        order = list(range(len(train)))
        random.Random(args.seed + epoch).shuffle(order)
        for offset in range(0, len(order), args.grad_accum):
            group = order[offset : offset + args.grad_accum]
            group_losses: list[float] = []
            valid_indices: list[int] = []
            for idx in group:
                try:
                    batch = move_batch(encoded_sample(idx), device, compute_dtype)
                    loss = response_loss(model, batch) if args.response_only_logits else model(**batch).loss
                    if loss is not None:
                        loss = loss * sample_weights[idx]
                    if loss is None or not torch.isfinite(loss):
                        log(f"warn: non-finite loss at record {idx}, skipping")
                        del batch, loss
                        continue
                    scaled_loss = loss / len(group)
                    if scaler is not None:
                        scaler.scale(scaled_loss).backward()
                    else:
                        scaled_loss.backward()
                    group_losses.append(float(loss.detach().item()))
                    valid_indices.append(idx)
                    del batch, loss, scaled_loss
                except torch.cuda.OutOfMemoryError:
                    log("CUDA out of memory during training")
                    optimizer.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    return 3
            used_lr = float(optimizer.param_groups[0]["lr"]) if optimizer.param_groups else 0.0
            reason = apply_gradients(optimizer, scheduler, scaler, valid=len(group_losses), divisor=len(group))
            if reason:
                skipped_updates += 1
                log(f"skipping optimizer and scheduler: {reason}")
                continue
            global_step += 1
            step_lines = [selection.lines[idx] for idx in valid_indices]
            applied_lines.update(step_lines)
            applied_by_source.update(train[idx].get("source_dataset") or "unknown" for idx in valid_indices)
            losses.extend(group_losses)
            last_loss = sum(group_losses) / len(group_losses)
            if first_loss is None:
                first_loss = last_loss
            elapsed = time.time() - start
            mem = torch.cuda.max_memory_allocated() / 1e9
            row = {
                "step": global_step,
                "epoch": epoch + 1,
                "records": len(group_losses),
                "train_jsonl_lines": step_lines,
                "loss": round(last_loss, 4),
                "lr": used_lr,
                "elapsed_s": round(elapsed, 1),
                "max_vram_gb": round(mem, 2),
            }
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            log(f"step {global_step}/{total_steps} epoch {epoch + 1} loss {last_loss:.4f} lr {row['lr']:.2e} elapsed {elapsed:.0f}s vram {mem:.1f}GB")
            if args.save_every and global_step % args.save_every == 0 and global_step < total_steps:
                ckpt_dir = out_dir / f"step_{global_step}"
                save_adapter(model, processor, ckpt_dir, image_max_pixels=args.image_max_pixels)
                checkpoints.append(str(ckpt_dir))
                log(f"saved intermediate LoRA checkpoint -> {ckpt_dir}")
            if args.max_steps and global_step >= args.max_steps:
                break
        if args.max_steps and global_step >= args.max_steps:
            break
    cache_info = encoded_sample.cache_info()
    encoded_sample.cache_clear()

    if global_step:
        log(f"saving LoRA adapter -> {out_dir}")
        save_adapter(model, processor, out_dir, image_max_pixels=args.image_max_pixels)
    else:
        log("ERROR: no optimizer updates, adapter was not saved")
    summary = {
        "status": "ok" if global_step else "no_updates",
        "skipped_updates": skipped_updates,
        "samples_encoded": cache_info.misses,
        "image_max_pixels": args.image_max_pixels,
        "first_image_batch": first_image_batch,
        "encoding_cache_hits": cache_info.hits,
        "encoding_cache_size": cache_info.maxsize,
        "base_model": args.model,
        "dataset": str(data_dir),
        "train_records": len(train),
        "train_jsonl_sha256": selection.sha256,
        "applied_records": len(losses),
        "unique_applied_records": len(applied_lines),
        "applied_by_source": dict(applied_by_source),
        "eval_overlap_checked": overlap_checked,
        "excluded_eval_overlap": selection.excluded_overlap,
        "allow_eval_overlap": args.allow_eval_overlap,
        "selected_by_source": dict(Counter(r.get("source_dataset") or "unknown" for r in train)),
        "seed": args.seed,
        "max_records": args.max_records,
        "max_steps": args.max_steps,
        "epochs": args.epochs,
        "grad_accum": args.grad_accum,
        "lr": args.lr,
        "dtype": args.dtype,
        "load_in_4bit": bool(args.load_in_4bit),
        "response_only_logits": args.response_only_logits,
        "omitted_audio_bytes": omitted_audio_bytes,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "include_chunks": bool(args.include_chunks),
        "stage": args.stage,
        "reward_weighting": bool(args.reward_weighting),
        "drop_click_labels": bool(args.drop_click_labels),
        "drop_grounding_labels": bool(args.drop_grounding_labels),
        "grounding_labels_dropped": dropped_labels,
        "output_format": ("compact" + ("+thought" if args.compact_thought else "")) if args.compact else "json",
        "swa": swa_info,
        "chunk_records": chunk_n,
        "prev_frame_records": prev_n,
        "optimizer_steps": global_step,
        "trainable_params": trainable,
        "tower_lora": args.tower_lora,
        "trainable_by_branch": branches,
        "vision_attention_params": attention_params,
        "total_params": total_params,
        "loss_first": round(first_loss, 4) if first_loss is not None else None,
        "loss_last": round(last_loss, 4) if last_loss is not None else None,
        "loss_mean": round(sum(losses) / len(losses), 4) if losses else None,
        "elapsed_s": round(time.time() - start, 1),
        "max_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "output_dir": str(out_dir),
        "checkpoints": checkpoints,
    }
    results_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    log(json.dumps(summary, ensure_ascii=False))
    return 0 if global_step else 4


if __name__ == "__main__":
    raise SystemExit(main())
