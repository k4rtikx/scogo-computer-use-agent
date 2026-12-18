"""Holo Omni audio adapter v3: audio embeddings replace the target instruction slot.

Prompt is the native Holo localization prompt with an empty target:
  [... image tokens ... "Your target is:" ] [projected audio tokens] [<|im_end|> assistant ... answer]
The fixed image+boilerplate prefix is prefilled into a KV cache once per image
group; each sample only runs the short audio+suffix through the language model.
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
REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import torch
from PIL import Image
from peft import LoraConfig, get_peft_model
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

from openskydive.holo_grounding import configure_image_pixels, location_prompt
from training.holo_omni_common import (
    AudioProjector, encode_audio_frames, encode_decoder_hidden, load_tts_map,
    make_cache_safe, resample_features, response_text, rope_core,
)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build_target_slot_example(processor, image: Image.Image, response: str):
    msgs = [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": location_prompt("")},
    ]}]
    prompt = processor.apply_chat_template(
        msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False,
        return_dict=True, return_tensors="pt",
    )
    full = processor.apply_chat_template(
        msgs + [{"role": "assistant", "content": [{"type": "text", "text": response}]}],
        tokenize=True, add_generation_prompt=False, enable_thinking=False,
        return_dict=True, return_tensors="pt",
    )
    prompt_len = int(prompt["input_ids"].shape[1])
    if not torch.equal(full["input_ids"][0, :prompt_len], prompt["input_ids"][0]):
        raise RuntimeError("prompt prefix mismatch")
    labels = full["input_ids"].clone()
    labels[:, :prompt_len] = -100
    im_end_id = int(processor.tokenizer.convert_tokens_to_ids("<|im_end|>"))
    positions = (full["input_ids"][0] == im_end_id).nonzero().flatten()
    if positions.numel() == 0:
        raise RuntimeError("no <|im_end|> boundary token")
    split = int(positions[0].item())
    keep = ("input_ids", "attention_mask", "pixel_values", "image_grid_thw", "mm_token_type_ids")
    full = {k: v for k, v in full.items() if k in keep}
    return full, labels, split


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--whisper", required=True)
    p.add_argument("--train-records", required=True)
    p.add_argument("--train-wav-dir", required=True)
    p.add_argument("--data-root", default="")
    p.add_argument("--tts-tsv", default="")
    p.add_argument("--image-max-pixels", type=int, default=1048576)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--projector-lr", type=float, default=1e-3)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--max-images", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", required=True)
    p.add_argument("--audio-cache", default="")
    p.add_argument("--audio-kind", default="whisper_frames",
                   choices=["whisper_frames", "whisper_decoder_hidden"])
    p.add_argument("--projector-init", default="", help="pretrained audio_projector.pt metadata to initialize projector")
    p.add_argument("--audio-tokens", type=int, default=0, help="resample audio features to fixed token count (0=variable)")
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
    data_root = Path(args.data_root) if args.data_root else Path(".")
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
    configure_image_pixels(proc, int(args.image_max_pixels))
    image_id = int(proc.image_token_id)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True,
        trust_remote_code=False, use_safetensors=True,
    )
    model.config.use_cache = False
    for param in model.model.visual.parameters():
        param.requires_grad = False
    placeholder_id = int(proc.tokenizer.encode("a", add_special_tokens=False)[0])
    if placeholder_id == image_id:
        raise RuntimeError("placeholder token equals image token")

    records = [json.loads(l) for l in Path(args.train_records).read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.max_images:
        imgs = sorted({r["image"] for r in records})
        random.Random(args.seed).shuffle(imgs)
        keep = set(imgs[:args.max_images])
        records = [r for r in records if r["image"] in keep]

    cache_path = Path(args.audio_cache) if args.audio_cache else out_dir / "audio_cache.pt"
    audio_cache = torch.load(cache_path, map_location="cpu", weights_only=True) if cache_path.exists() else {}
    log(f"audio cache {len(audio_cache)} kind={args.audio_kind}")
    wav_dir = Path(args.train_wav_dir)
    missing = [r for r in records if r["id"] not in audio_cache and (wav_dir / f"{r['id']}.wav").exists()]
    if missing:
        from transformers import WhisperProcessor
        wproc = WhisperProcessor.from_pretrained(args.whisper, local_files_only=True)
        if args.audio_kind == "whisper_frames":
            from transformers import WhisperModel
            whisper = WhisperModel.from_pretrained(args.whisper, local_files_only=True, dtype=torch.bfloat16).to(device).eval()
            for p_ in whisper.parameters():
                p_.requires_grad = False
            tts_map = {}
        else:
            from transformers import WhisperForConditionalGeneration
            whisper = WhisperForConditionalGeneration.from_pretrained(
                args.whisper, local_files_only=True, dtype=torch.bfloat16
            ).to(device).eval()
            tts_map = load_tts_map(args.tts_tsv) if args.tts_tsv else {}
        t0 = time.time()
        encoded = 0
        for i, rec in enumerate(missing):
            wav_path = wav_dir / f"{rec['id']}.wav"
            if args.audio_kind == "whisper_frames":
                feat = encode_audio_frames(whisper, wproc, wav_path, device)
            else:
                text = tts_map.get(rec["id"]) or rec.get("instruction") or rec.get("task") or ""
                feat = encode_decoder_hidden(whisper, wproc, wav_path, text, device)
            if feat is None:
                continue
            audio_cache[rec["id"]] = feat.cpu()
            encoded += 1
            if (i + 1) % 200 == 0:
                log(f"audio encode {i + 1}/{len(missing)} elapsed={time.time() - t0:.0f}s")
        torch.save(audio_cache, cache_path)
        log(f"audio cache saved {len(audio_cache)} (+{encoded})")
        del whisper, wproc
    torch.cuda.empty_cache()
    records = [r for r in records if r["id"] in audio_cache]
    log(f"records with audio={len(records)} images={len(set(r['image'] for r in records))}")

    targets = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj|out_proj|in_proj_qkv|in_proj_z|in_proj_b|in_proj_a)$"
    cfg = LoraConfig(r=int(args.lora_r), lora_alpha=int(args.lora_alpha), lora_dropout=0.05,
                     task_type="CAUSAL_LM", target_modules=targets)
    model = get_peft_model(model, cfg)
    hidden_size = int(model.config.text_config.hidden_size)
    projector = AudioProjector(audio_cache[records[0]["id"]].size(-1), hidden_size).to(device)
    fixed_tokens = int(args.audio_tokens)
    if args.projector_init:
        init_meta = torch.load(args.projector_init, map_location="cpu", weights_only=True)
        projector.load_state_dict(init_meta["projector"])
        if fixed_tokens <= 0:
            fixed_tokens = int(init_meta.get("audio_tokens", init_meta.get("tokens", 0)) or 0)
        log(f"projector initialized from {args.projector_init} tokens={fixed_tokens} cos={init_meta.get('cos')}")
    model.to(device).train()
    projector.train()
    core = rope_core(model)
    trainable = [p_ for p_ in model.parameters() if p_.requires_grad] + list(projector.parameters())
    log(f"trainable params={sum(p_.numel() for p_ in trainable) / 1e6:.2f}M")
    optimizer = torch.optim.AdamW([
        {"params": [p_ for p_ in model.parameters() if p_.requires_grad], "lr": float(args.lr)},
        {"params": list(projector.parameters()), "lr": float(args.projector_lr)},
    ], weight_decay=0.0)
    by_image = {}
    for rec in records:
        by_image.setdefault(rec["image"], []).append(rec)
    images = sorted(by_image)
    steps_per_epoch = math.ceil(len(records) / max(1, int(args.grad_accum)))
    total_steps = max(1, steps_per_epoch * int(args.epochs))
    warmup = max(1, min(20, total_steps // 20))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / warmup) * max(0.0, 1.0 - s / total_steps)
    )
    step = 0
    t_start = time.time()
    losses = []
    update(stage="train", step=0, total_steps=total_steps, epoch=0, records=len(records))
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
            prefix_cache = None
            prefix_version = -1
            for img in order:
                group = list(by_image[img])
                random.shuffle(group)
                image = None
                img_path = Path(img)
                if not img_path.is_absolute():
                    img_path = data_root / img_path
                for rec in group:
                    response = response_text(rec)
                    if image is None:
                        with Image.open(img_path) as im:
                            image = im.convert("RGB")
                    full, labels, prefix_len = build_target_slot_example(proc, image, response)
                    full_ids = full["input_ids"]
                    prefix_ids = full_ids[:, :prefix_len]
                    suffix_ids = full_ids[:, prefix_len:]
                    suffix_labels = labels[:, prefix_len:]
                    mm = full["mm_token_type_ids"]
                    prefix_mm = mm[:, :prefix_len]
                    suffix_mm = mm[:, prefix_len:]
                    grid = full["image_grid_thw"]
                    pv = full["pixel_values"].to(torch.bfloat16)
                    audio_raw = audio_cache[rec["id"]]
                    if fixed_tokens > 0:
                        audio_raw = resample_features(audio_raw, fixed_tokens)
                    ta = int(audio_raw.size(0))
                    audio_emb = projector(audio_raw.to(device, torch.float32))

                    audio_ids = torch.full((1, ta), placeholder_id, dtype=full_ids.dtype)
                    aug_ids = torch.cat([prefix_ids, audio_ids, suffix_ids], dim=1).to(device)
                    audio_mm = torch.zeros((1, ta), dtype=mm.dtype)
                    aug_mm = torch.cat([prefix_mm, audio_mm, suffix_mm], dim=1).to(device)
                    aug_attn = torch.ones_like(aug_ids)
                    vis_pos, _ = core.get_rope_index(
                        aug_ids, image_grid_thw=grid.to(device), attention_mask=aug_attn,
                        mm_token_type_ids=aug_mm,
                    )
                    embeds = model.get_input_embeddings()
                    suffix_embeds = embeds(suffix_ids.to(device))
                    audio_prefix = audio_emb.unsqueeze(0).to(device=suffix_embeds.device, dtype=suffix_embeds.dtype)
                    suffix_inputs_embeds = torch.cat([audio_prefix, suffix_embeds], dim=1)
                    aug_labels = torch.cat([
                        torch.full((1, ta), -100, dtype=labels.dtype, device=device),
                        suffix_labels.to(device),
                    ], dim=1)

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
                    out = model(
                        inputs_embeds=suffix_inputs_embeds,
                        attention_mask=aug_attn,
                        position_ids=vis_pos[:, :, prefix_len:],
                        labels=aug_labels,
                        cache=sample_cache,
                        use_cache=True,
                    )
                    del sample_cache
                    loss = out.loss
                    if not torch.isfinite(loss):
                        raise RuntimeError("non-finite loss")
                    (loss / max(1, int(args.grad_accum))).backward()
                    lv = float(loss.detach())
                    loss_acc += lv
                    window_acc += lv
                    window_n += 1
                    count_epoch += 1
                    pending += 1
                    del aug_ids, aug_mm, aug_attn, vis_pos, suffix_embeds, suffix_inputs_embeds
                    del aug_labels, out, loss, audio_prefix, audio_emb, full, labels
                    del audio_ids, audio_mm, prefix_mm, suffix_mm
                    if pending >= int(args.grad_accum):
                        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                        scheduler.step()
                        step += 1
                        pending = 0
                        update(stage="train", epoch=epoch, step=step, total_steps=total_steps,
                               loss=round(loss_acc / max(1, count_epoch), 5),
                               window_loss=round(window_acc / max(1, window_n), 5),
                               elapsed_s=round(time.time() - t_start, 1),
                               lr=round(float(optimizer.param_groups[0]["lr"]), 8))
                        if step % 5 == 0:
                            log(f"epoch {epoch} step {step}/{total_steps} loss={loss_acc / max(1, count_epoch):.4f} "
                                f"recent={window_acc / max(1, window_n):.4f} elapsed={time.time() - t_start:.0f}s")
                        window_acc = 0.0
                        window_n = 0
                image = None
                prefix_cache = None
                prefix_version = -1
            if pending:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                step += 1
            losses.append(round(loss_acc / max(1, count_epoch), 5))
            log(f"epoch {epoch} loss={losses[-1]}")
            model.save_pretrained(out_dir / f"epoch_{epoch}")
            meta = {"projector": projector.state_dict(), "placeholder_id": placeholder_id,
                    "whisper": args.whisper, "image_max_pixels": int(args.image_max_pixels),
                    "layout": "target_slot_audio", "audio_kind": args.audio_kind,
                    "audio_tokens": fixed_tokens}
            torch.save(meta, out_dir / f"epoch_{epoch}" / "audio_projector.pt")
        merged_dir = out_dir / "merged"
        merged_dir.mkdir(exist_ok=True)
        merged = model.merge_and_unload()
        merged.save_pretrained(merged_dir, safe_serialization=True)
        proc.save_pretrained(merged_dir)
        for name in ("chat_template.jinja", "preprocessor_config.json", "video_preprocessor_config.json"):
            src = Path(args.model) / name
            if src.exists() and not (merged_dir / name).exists():
                (merged_dir / name).write_bytes(src.read_bytes())
        meta = {"projector": projector.state_dict(), "placeholder_id": placeholder_id,
                "whisper": args.whisper, "image_max_pixels": int(args.image_max_pixels),
                "layout": "target_slot_audio", "audio_kind": args.audio_kind,
                "audio_tokens": fixed_tokens}
        torch.save(meta, merged_dir / "audio_projector.pt")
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
