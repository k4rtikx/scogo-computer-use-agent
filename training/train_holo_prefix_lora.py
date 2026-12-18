"""LoRA text grounding trainer for Holo-3.1 with shared-prefix KV caching.

Uses the native Holo localization prompt with actual target text tokens in the
suffix, so training matches inference exactly. The fixed image+boilerplate
prefix is prefilled once per image group/optimizer version and cloned for each
record; only LoRA on the language model (plus suffix activations) is trained.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "NO")
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import torch
from PIL import Image
from peft import LoraConfig, get_peft_model
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
import openskydive.holo_grounding as hg
from training.holo_omni_common import make_cache_safe, response_text, rope_core


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def target_for(rec):
    if rec.get("holo_target"):
        return str(rec["holo_target"]).strip()
    t = str(rec.get("task") or rec.get("instruction") or "").strip()
    if rec.get("source") == "groundcua":
        import re
        t = re.sub(r"^Click\s+", "", t).removesuffix(".").strip()
    return t


def build_image_prefix(proc, image, image_max_pixels, newline_id):
    msgs = [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": hg.location_prompt("")},
    ]}]
    pe = proc.apply_chat_template(
        msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False,
        return_dict=True, return_tensors="pt",
    )
    ids = pe["input_ids"]
    im_end_id = int(proc.tokenizer.convert_tokens_to_ids("<|im_end|>"))
    positions = (ids[0] == im_end_id).nonzero().flatten()
    if positions.numel() == 0:
        raise RuntimeError("no <|im_end|> boundary in empty prompt")
    split = int(positions[0].item())
    prefix_ids = ids[:, :split]
    closing_ids = ids[0, split:].tolist()  # starts with <|im_end|> ... assistant header/think
    keep = ("input_ids", "attention_mask", "pixel_values", "image_grid_thw", "mm_token_type_ids")
    pe = {k: v for k, v in pe.items() if k in keep}
    return prefix_ids, pe["mm_token_type_ids"][:, :split], pe["pixel_values"].to(torch.bfloat16), pe["image_grid_thw"], closing_ids


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--train-records", required=True)
    p.add_argument("--data-root", default="")
    p.add_argument("--image-max-pixels", type=int, default=1048576)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--max-images", type=int, default=0)
    p.add_argument("--save-steps", default="")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", required=True)
    p.add_argument("--status", default="")
    p.add_argument("--alerts", default="")
    args = p.parse_args(argv)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda")
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    status_path = Path(args.status) if args.status else out_dir / "status.json"
    alerts_path = Path(args.alerts) if args.alerts else out_dir / "alerts.jsonl"
    alerts_path.write_text("", encoding="utf-8")
    status = {"stage": "load", "updated_at": time.time()}

    def update(**kw):
        status.update(kw)
        status["updated_at"] = time.time()
        status_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = status_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(status_path)

    update()
    proc = AutoProcessor.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    hg.configure_image_pixels(proc, int(args.image_max_pixels))
    tokenizer = proc.tokenizer
    im_end_id = int(tokenizer.convert_tokens_to_ids("<|im_end|>"))
    newline_ids = tokenizer.encode("\n", add_special_tokens=False)
    if len(newline_ids) != 1:
        raise RuntimeError(f"unexpected newline tokenization {newline_ids}")
    newline_id = int(newline_ids[0])
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True,
        trust_remote_code=False, use_safetensors=True,
    )
    model.config.use_cache = False
    for param in model.model.visual.parameters():
        param.requires_grad = False
    targets = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj|out_proj|in_proj_qkv|in_proj_z|in_proj_b|in_proj_a)$"
    cfg = LoraConfig(r=int(args.lora_r), lora_alpha=int(args.lora_alpha), lora_dropout=0.05,
                     task_type="CAUSAL_LM", target_modules=targets)
    model = get_peft_model(model, cfg)
    model.to(device).train()
    core = rope_core(model)
    trainable = [p_ for p_ in model.parameters() if p_.requires_grad]
    log(f"trainable params={sum(p_.numel() for p_ in trainable)/1e6:.2f}M")
    records = [json.loads(l) for l in Path(args.train_records).read_text(encoding="utf-8").splitlines() if l.strip()]
    # Drop giant OCR/editor-text instructions that explode suffix length and VRAM.
    records = [r for r in records
               if len(tokenizer.encode(target_for(r), add_special_tokens=False)) <= 64]
    log(f"records after target filter={len(records)}")
    data_root = Path(args.data_root) if args.data_root else Path(".")
    by_image = {}
    for r in records:
        by_image.setdefault(r["image"], []).append(r)
    images = sorted(by_image)
    if args.max_images:
        random.Random(args.seed).shuffle(images)
        images = sorted(images[:args.max_images])
        records = [r for img in images for r in by_image[img]]
    optimizer = torch.optim.AdamW(trainable, lr=float(args.lr), weight_decay=0.0)
    steps_per_epoch = math.ceil(len(records) / max(1, int(args.grad_accum)))
    total_steps = max(1, steps_per_epoch * int(args.epochs))
    warmup = max(1, min(20, total_steps // 20))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / warmup) * max(0.0, 1.0 - s / total_steps)
    )
    save_steps = {int(x) for x in args.save_steps.split(",") if x.strip()} if args.save_steps else set()
    embed = model.get_input_embeddings()
    step = 0
    t_start = time.time()
    losses = []
    update(stage="train", step=0, total_steps=total_steps, epoch=0, records=len(records), images=len(images))
    try:
        for epoch in range(1, int(args.epochs) + 1):
            order = list(images)
            random.shuffle(order)
            optimizer.zero_grad(set_to_none=True)
            pending = 0
            loss_acc = 0.0
            window_acc = 0.0
            window_n = 0
            count_epoch = 0
            for img in order:
                group = list(by_image[img])
                random.shuffle(group)
                img_path = Path(img)
                if not img_path.is_absolute():
                    img_path = data_root / img_path
                with Image.open(img_path) as im:
                    image = im.convert("RGB")
                prefix_ids, prefix_mm, pv, grid, closing_ids = build_image_prefix(
                    proc, image, args.image_max_pixels, newline_id
                )
                prefix_len = int(prefix_ids.shape[1])
                prefix_cache = None
                prefix_version = -1
                image = None
                for rec in group:
                    target = target_for(rec)
                    response = response_text(rec)
                    target_ids = tokenizer.encode("\n" + target, add_special_tokens=False)
                    resp_ids = tokenizer.encode(response, add_special_tokens=False)
                    suffix_ids = target_ids + closing_ids + resp_ids + [im_end_id, newline_id]
                    prompt_tail_len = len(target_ids) + len(closing_ids)
                    suffix_labels = [-100] * prompt_tail_len + resp_ids + [im_end_id, newline_id]
                    suffix_ids_t = torch.tensor([suffix_ids], dtype=torch.long, device=device)
                    labels_t = torch.tensor([suffix_labels], dtype=torch.long, device=device)
                    full_ids = torch.cat([prefix_ids, suffix_ids_t.cpu()], dim=1).to(device)
                    zeros_mm = torch.zeros((1, len(suffix_ids)), dtype=prefix_mm.dtype)
                    full_mm = torch.cat([prefix_mm, zeros_mm], dim=1).to(device)
                    full_attn = torch.ones_like(full_ids)
                    vis_pos, _ = core.get_rope_index(
                        full_ids, image_grid_thw=grid.to(device), attention_mask=full_attn,
                        mm_token_type_ids=full_mm,
                    )
                    if prefix_cache is None or prefix_version != step:
                        with torch.no_grad():
                            pref = model(
                                input_ids=prefix_ids.to(device),
                                attention_mask=torch.ones_like(prefix_ids, device=device),
                                pixel_values=pv.to(device), image_grid_thw=grid.to(device),
                                mm_token_type_ids=prefix_mm.to(device),
                                position_ids=vis_pos[:, :, :prefix_len], use_cache=True,
                            )
                        prefix_cache = pref.cache
                        prefix_version = step
                        del pref
                    sample_cache = make_cache_safe(copy.deepcopy(prefix_cache))
                    suffix_embeds = embed(suffix_ids_t)
                    out = model(
                        inputs_embeds=suffix_embeds,
                        attention_mask=full_attn,
                        position_ids=vis_pos[:, :, prefix_len:],
                        labels=labels_t,
                        cache=sample_cache,
                        use_cache=True,
                    )
                    loss = out.loss
                    if not torch.isfinite(loss):
                        raise RuntimeError("non-finite loss")
                    (loss / max(1, int(args.grad_accum))).backward()
                    lv = float(loss.detach())
                    loss_acc += lv; window_acc += lv; window_n += 1; count_epoch += 1; pending += 1
                    # Break the bound-method reference cycles on the cloned cache so CUDA
                    # tensors are refcount-freed immediately instead of piling up until GC.
                    for _layer in getattr(sample_cache, "layers", []):
                        for _attr in ("update_conv_state", "update_recurrent_state"):
                            if _attr in _layer.__dict__:
                                delattr(_layer, _attr)
                    del sample_cache
                    del full_ids, zeros_mm, full_mm, full_attn, vis_pos, suffix_ids_t, labels_t, suffix_embeds, out, loss
                    if pending == int(args.grad_accum):
                        import gc
                        gc.collect()
                    if pending >= int(args.grad_accum):
                        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                        scheduler.step()
                        step += 1; pending = 0
                        update(stage="train", epoch=epoch, step=step, total_steps=total_steps,
                               loss=round(loss_acc / max(1, count_epoch), 5),
                               window_loss=round(window_acc / max(1, window_n), 5),
                               elapsed_s=round(time.time() - t_start, 1),
                               vram_gb=round(torch.cuda.memory_allocated() / 1e9, 2),
                               peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
                               lr=round(float(optimizer.param_groups[0]["lr"]), 8))
                        if step % 5 == 0:
                            log(f"epoch {epoch} step {step}/{total_steps} loss={loss_acc/max(1,count_epoch):.4f} "
                                f"recent={window_acc/max(1,window_n):.4f} elapsed={time.time()-t_start:.0f}s")
                        if step in save_steps:
                            model.save_pretrained(out_dir / f"step_{step}")
                            log(f"saved adapter step_{step}")
                        window_acc = 0.0; window_n = 0
                prefix_cache = None
            if pending:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                step += 1
            losses.append(round(loss_acc / max(1, count_epoch), 5))
            log(f"epoch {epoch} loss={losses[-1]}")
            model.save_pretrained(out_dir / f"epoch_{epoch}")
        merged_dir = out_dir / "merged"
        merged_dir.mkdir(exist_ok=True)
        merged = model.merge_and_unload()
        merged.save_pretrained(merged_dir, safe_serialization=True)
        proc.save_pretrained(merged_dir)
        for name in ("chat_template.jinja", "preprocessor_config.json", "video_preprocessor_config.json"):
            src = Path(args.model) / name
            if src.exists() and not (merged_dir / name).exists():
                (merged_dir / name).write_bytes(src.read_bytes())
        (out_dir / "results.json").write_text(json.dumps({
            "model": args.model, "merged_output": str(merged_dir), "records": len(records),
            "images": len(images), "losses": losses, "steps": step,
            "elapsed_s": round(time.time() - t_start, 1),
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        update(stage="done", done_flag=True, loss=losses[-1] if losses else None)
        log("done")
        return 0
    except Exception as exc:
        update(stage="error", error=repr(exc), done_flag=True)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
