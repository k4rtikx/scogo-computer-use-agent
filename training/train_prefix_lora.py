"""Compact-policy LoRA training for Qwen2.5-Omni with shared-prefix KV caching.

Each image group shares the frozen system prompt + user image prefix.  The
prefix is prefilled once per image (and per optimizer version) under the active
LoRA weights, then its KV cache is cloned for every record of that image; only
the short suffix (task text + supervised response) runs forward/backward.
This makes native 1080P (2-3K visual tokens) training ~10x faster and reduces
VRAM because no gradients are checkpointed through the vision prefix.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path

if sys.platform == "win32":
    os.environ.setdefault("USE_HUB_KERNELS", "NO")

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402
from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration  # noqa: E402

from adapter_metadata import save_adapter  # noqa: E402
from omni_lora import lora_targets, trainable_by_branch  # noqa: E402
from openskydive.omni_images import configure_image_pixels, image_grid_info, omit_audio_tower  # noqa: E402
from train_lora import encode_sample  # noqa: E402


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--init-adapter", default="", help="Existing PEFT adapter to continue training")
    p.add_argument("--data", required=True, help="Directory containing train.jsonl")
    p.add_argument("--image-root", default="", help="Directory used to resolve relative image paths")
    p.add_argument("--output", required=True)
    p.add_argument("--image-max-pixels", type=int, default=2359296,
                   help="Processor pixel budget; 2359296 preserves 1080P after 28px smart_resize")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--max-records", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-steps", default="",
                   help="Comma-separated optimizer steps to save adapter checkpoints (final always saved)")
    p.add_argument("--status", default="")
    p.add_argument("--log", default="")
    args = p.parse_args(argv)

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda")
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    status_path = Path(args.status) if args.status else out_dir / "status.json"
    log_path = Path(args.log) if args.log else out_dir / "train.log"
    log_file = log_path.open("a", encoding="utf-8")

    def write_log(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_file.write(line + "\n")
        log_file.flush()

    status = {"stage": "load", "updated_at": time.time()}

    def update(**kw) -> None:
        status.update(kw)
        status["updated_at"] = time.time()
        status_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = status_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(status_path)

    update()
    data_dir = Path(args.data)
    image_root = Path(args.image_root) if args.image_root else data_dir
    records = [json.loads(l) for l in (data_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    supported, dropped = [], 0
    for r in records:
        if (r.get("target_kind", "single") != "single" or r.get("audio") or r.get("prev_image")
                or r.get("history")):
            dropped += 1
            continue
        supported.append(r)
    records = supported
    if args.max_records:
        random.Random(args.seed).shuffle(records)
        records = records[:args.max_records]
    if not records:
        raise SystemExit("no supported single-frame text/image records")
    write_log(f"records={len(records)} dropped={dropped} images={len({r['image'] for r in records})}")

    write_log(f"loading processor: {args.model}")
    processor = Qwen2_5OmniProcessor.from_pretrained(args.model, local_files_only=True)
    configure_image_pixels(processor, args.image_max_pixels)
    image_token_id = int(processor.image_token_id)

    write_log(f"loading thinker model: {args.model} (bf16, sdpa)")
    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
        local_files_only=True,
    )
    omitted = omit_audio_tower(model)
    model.config.use_cache = False
    if args.init_adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            **lora_targets("none"),
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)
    model.to(device)
    model.train()
    thinker = model.get_base_model()
    branches = trainable_by_branch(model, "none")
    trainable = [param for param in model.parameters() if param.requires_grad]
    write_log(f"audio_omitted_mib={omitted / 2**20:.1f} trainable={sum(x.numel() for x in trainable):,} "
              f"branches={branches}")

    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)
    by_image: dict[str, list[dict]] = {}
    for r in records:
        by_image.setdefault(str(r["image"]), []).append(r)
    steps_per_epoch = math.ceil(len(records) / max(1, args.grad_accum))
    total_steps = steps_per_epoch * args.epochs
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    warmup = max(1, min(10, total_steps // 20))
    save_steps = {int(x) for x in args.save_steps.split(",") if x.strip()} if args.save_steps else set()

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / warmup
        progress = min(1.0, float(step - warmup + 1) / max(1, total_steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    embed = model.get_input_embeddings()
    step = 0
    pending = 0
    loss_acc = 0.0
    count_acc = 0
    window_acc = 0.0
    window_n = 0
    t_start = time.time()
    saved_steps = set()
    logged_first = False
    update(stage="train", step=0, total_steps=total_steps, epoch=0, records=len(records),
           images=len(by_image), trainable=sum(x.numel() for x in trainable), image_max_pixels=args.image_max_pixels)

    def save_checkpoint(tag_step: int) -> None:
        ckpt = out_dir / f"checkpoint-{tag_step}"
        save_adapter(model, processor, ckpt, image_max_pixels=args.image_max_pixels)
        saved_steps.add(tag_step)
        write_log(f"saved {ckpt}")

    try:
        for epoch in range(1, args.epochs + 1):
            order = list(by_image)
            random.shuffle(order)
            loss_acc = count_acc = 0
            window_acc = window_n = 0
            for img in order:
                if args.max_steps and step >= args.max_steps:
                    break
                group = list(by_image[img])
                random.shuffle(group)
                img_path = Path(img)
                if not img_path.is_absolute():
                    img_path = image_root / img_path
                # Build shared prefix tensors from the first record of this image.
                first = encode_sample(group[0], image_root, processor, compact=True)
                full_first = first["input_ids"]
                ipos = (full_first[0] == image_token_id).nonzero().flatten()
                if ipos.numel() == 0:
                    raise RuntimeError(f"no image tokens for {img}")
                prefix_len = int(ipos[-1].item()) + 1
                prefix_ids = full_first[:, :prefix_len].contiguous()
                prefix_ids_dev = prefix_ids.to(device)
                pv = first["pixel_values"].to(torch.bfloat16).to(device)
                grid = first["image_grid_thw"].to(device)
                if not logged_first:
                    update(first_image_batch=image_grid_info(processor, first))
                    logged_first = True
                del first

                prefix_cache = None
                prefix_version = -1
                prefix_pos = None
                for rec in group:
                    if args.max_steps and step >= args.max_steps:
                        break
                    sample = encode_sample(rec, image_root, processor, compact=True)
                    full_ids = sample["input_ids"]
                    labels = sample["labels"]
                    if full_ids.shape[1] <= prefix_len:
                        raise RuntimeError(f"short sequence for {rec.get('id')}")
                    if not torch.equal(full_ids[:, :prefix_len], prefix_ids):
                        raise RuntimeError(f"prefix drift for {rec.get('id')}")
                    suffix_ids = full_ids[:, prefix_len:].contiguous()
                    suffix_labels = labels[:, prefix_len:].contiguous()
                    del sample["pixel_values"]

                    full_ids_dev = full_ids.to(device)
                    attn_full = torch.ones_like(full_ids_dev)
                    grid_dev = grid if grid.device == device else grid.to(device)
                    full_pos, _ = thinker.model.get_rope_index(
                        full_ids_dev, grid_dev, None, attn_full, False, None, None
                    )
                    if prefix_pos is None:
                        prefix_pos = full_pos[:, :, :prefix_len].contiguous()
                    cur_prefix_pos = full_pos[:, :, :prefix_len]
                    if not torch.equal(cur_prefix_pos, prefix_pos):
                        prefix_pos = cur_prefix_pos.contiguous()
                        prefix_cache = None
                    suffix_pos = full_pos[:, :, prefix_len:].contiguous()

                    need_prefix = prefix_cache is None or prefix_version != step
                    if need_prefix:
                        model.eval()
                        with torch.no_grad():
                            pref = model(
                                input_ids=prefix_ids_dev,
                                attention_mask=torch.ones_like(prefix_ids_dev),
                                position_ids=prefix_pos,
                                pixel_values=pv,
                                image_grid_thw=grid_dev,
                                use_cache=True,
                            )
                            prefix_cache = pref.cache
                            del pref
                        prefix_version = step
                        model.train()

                    sample_cache = copy.deepcopy(prefix_cache)
                    suffix_ids_dev = suffix_ids.to(device)
                    suffix_labels_dev = suffix_labels.to(device)
                    suffix_embeds = embed(suffix_ids_dev)
                    out = model(
                        inputs_embeds=suffix_embeds,
                        attention_mask=attn_full,
                        position_ids=suffix_pos,
                        labels=suffix_labels_dev,
                        cache=sample_cache,
                        use_cache=True,
                    )
                    loss = out.loss
                    if not torch.isfinite(loss):
                        raise RuntimeError(f"non-finite loss at step {step}")
                    (loss / max(1, args.grad_accum)).backward()
                    lv = float(loss.detach())
                    loss_acc += lv
                    count_acc += 1
                    window_acc += lv
                    window_n += 1
                    pending += 1

                    del full_ids_dev, attn_full, full_pos, suffix_pos, sample_cache, out, loss
                    del suffix_ids_dev, suffix_labels_dev, suffix_embeds
                    del full_ids, labels, suffix_ids, suffix_labels

                    if pending >= args.grad_accum:
                        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0))
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                        scheduler.step()
                        step += 1
                        pending = 0
                        lr_now = float(optimizer.param_groups[0]["lr"])
                        update(stage="train", epoch=epoch, step=step, total_steps=total_steps,
                               grad_norm=round(grad_norm, 5),
                               loss=round(loss_acc / max(1, count_acc), 5),
                               window_loss=round(window_acc / max(1, window_n), 5),
                               elapsed_s=round(time.time() - t_start, 1),
                               vram_gb=round(torch.cuda.memory_allocated() / 1e9, 2),
                               peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
                               lr=round(lr_now, 8))
                        if step % 5 == 0 or step == total_steps:
                            write_log(f"epoch {epoch} step {step}/{total_steps} "
                                      f"loss={loss_acc / max(1, count_acc):.4f} "
                                      f"recent={window_acc / max(1, window_n):.4f} "
                                      f"lr={lr_now:.2e} gnorm={grad_norm:.3f} elapsed={time.time() - t_start:.0f}s "
                                      f"vram={torch.cuda.memory_allocated() / 1e9:.2f}GB")
                            window_acc = 0.0
                            window_n = 0
                        if step in save_steps:
                            save_checkpoint(step)
                        if args.max_steps and step >= args.max_steps:
                            break
                    # step may have advanced; prefix cache will be refreshed next record
                    gc.collect()
                prefix_cache = None
                del pv, grid, prefix_ids_dev, prefix_pos
                torch.cuda.empty_cache()
                if args.max_steps and step >= args.max_steps:
                    break
            if pending:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                step += 1
                pending = 0
                write_log(f"epoch {epoch} flushed partial step -> {step}/{total_steps} "
                          f"loss={loss_acc / max(1, count_acc):.4f} elapsed={time.time() - t_start:.0f}s")
            if args.max_steps and step >= args.max_steps:
                break
        final_dir = out_dir / "final"
        save_adapter(model, processor, final_dir, image_max_pixels=args.image_max_pixels)
        write_log(f"saved final {final_dir}")
        results = {
            "model": args.model,
            "output": str(out_dir),
            "records": len(records),
            "images": len(by_image),
            "steps": step,
            "total_steps": total_steps,
            "final_loss": round(loss_acc / max(1, count_acc), 5),
            "elapsed_s": round(time.time() - t_start, 1),
            "image_max_pixels": args.image_max_pixels,
            "saved_steps": sorted(saved_steps),
        }
        (out_dir / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        update(stage="done", done_flag=True, final_loss=results["final_loss"], elapsed_s=results["elapsed_s"])
        write_log("done")
        return 0
    except Exception as exc:
        update(stage="error", error=repr(exc), done_flag=True)
        write_log(f"ERROR {exc!r}")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
