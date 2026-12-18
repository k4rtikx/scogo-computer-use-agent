"""Test whether base Holo can ground with resampled soft text-embedding targets at the target slot."""
from __future__ import annotations
import argparse, json, math, os, sys, time

from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "NO")
REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
import openskydive.holo_grounding as hg
from training.holo_omni_common import load_tts_map, normalize_transcript, resample_features


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--test-records", required=True)
    p.add_argument("--test-tts-tsv", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--tokens", type=int, default=8)
    p.add_argument("--out", required=True)
    p.add_argument("--max-records", type=int, default=0)
    args = p.parse_args()
    device = torch.device("cuda")
    proc = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    hg.configure_image_pixels(proc, 1048576)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa",
        local_files_only=True, use_safetensors=True,
    ).to(device).eval()
    embed = model.get_input_embeddings()
    tokenizer = proc.tokenizer
    im_end_id = int(tokenizer.convert_tokens_to_ids("<|im_end|>"))
    eos_ids = set()
    gc = getattr(model.generation_config, "eos_token_id", None)
    if isinstance(gc, (list, tuple)):
        eos_ids.update(int(v) for v in gc if v is not None)
    elif gc is not None:
        eos_ids.add(int(gc))
    if tokenizer.eos_token_id is not None:
        eos_ids.add(tokenizer.eos_token_id)
    if im_end_id >= 0:
        eos_ids.add(im_end_id)
    rows = [json.loads(l) for l in Path(args.test_records).read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.max_records:
        rows = rows[:args.max_records]
    tts_map = load_tts_map(Path(args.test_tts_tsv))
    data_root = Path(args.data)
    hits = cen = strict = 0
    errs = []; lat = []
    samples = []
    for i, rec in enumerate(rows):
        img_path = Path(rec["image"])
        if not img_path.is_absolute():
            img_path = data_root / img_path
        with Image.open(img_path) as im:
            image = im.convert("RGB")
        text = normalize_transcript(tts_map.get(rec["id"], rec.get("instruction", "")))
        q_ids = tokenizer(text, add_special_tokens=False).input_ids
        with torch.inference_mode():
            e = embed(torch.tensor(q_ids, device=device).unsqueeze(0))[0].float()
            e = resample_features(e, args.tokens)
            audio_emb = e.to(torch.bfloat16)
            msgs = [{"role": "user", "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": hg.location_prompt("")},
            ]}]
            prompt = proc.apply_chat_template(
                msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False,
                return_dict=True, return_tensors="pt",
            )
            prompt = {k: v for k, v in prompt.items() if k in (
                "input_ids", "attention_mask", "pixel_values", "image_grid_thw", "mm_token_type_ids"
            )}
            prompt = {k: v.to(device) if torch.is_tensor(v) else v for k, v in prompt.items()}
            prompt["pixel_values"] = prompt["pixel_values"].to(torch.bfloat16)
            ids = prompt["input_ids"]
            pos_im = (ids[0] == im_end_id).nonzero().flatten()
            prefix_len = int(pos_im[0].item())
            prefix_ids = ids[:, :prefix_len]; suffix_ids = ids[:, prefix_len:]
            prefix_mm = prompt["mm_token_type_ids"][:, :prefix_len]
            suffix_mm = prompt["mm_token_type_ids"][:, prefix_len:]
            ta = int(audio_emb.shape[0])
            audio_ids = torch.full((1, ta), 64, dtype=ids.dtype, device=device)
            aug_ids = torch.cat([prefix_ids, audio_ids, suffix_ids], dim=1)
            aug_mm = torch.cat([prefix_mm, torch.zeros((1, ta), dtype=prefix_mm.dtype, device=device), suffix_mm], dim=1)
            aug_attn = torch.ones_like(aug_ids)
            vis_pos, rope_deltas = model.model.get_rope_index(
                aug_ids, image_grid_thw=prompt["image_grid_thw"],
                attention_mask=aug_attn, mm_token_type_ids=aug_mm,
            )
            embeds = model.get_input_embeddings()
            inputs_embeds = torch.cat([embeds(prefix_ids), audio_emb.unsqueeze(0), embeds(suffix_ids)], dim=1)
            t0 = time.perf_counter()
            out = model(
                input_ids=aug_ids, inputs_embeds=inputs_embeds, attention_mask=aug_attn,
                mm_token_type_ids=aug_mm, pixel_values=prompt["pixel_values"],
                image_grid_thw=prompt["image_grid_thw"], position_ids=vis_pos,
                cache=None, use_cache=True, logits_to_keep=1,
            )
            cache = out.cache
            model.model.rope_deltas = rope_deltas
            next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            gen_ids = []; attn = aug_attn
            for step in range(24):
                tok = int(next_token.item())
                if tok in eos_ids:
                    break
                gen_ids.append(tok)
                if "}" in tokenizer.decode(gen_ids, skip_special_tokens=True):
                    break
                attn = torch.cat([attn, torch.ones((1, 1), dtype=attn.dtype, device=device)], dim=1)
                next_pos = (attn.long().sum(-1, keepdim=True) - 1) + rope_deltas
                pos = next_pos.view(1, 1, 1).expand(3, 1, 1)
                h = model.model.language_model(input_ids=next_token, attention_mask=attn, position_ids=pos, cache=cache, use_cache=True)
                next_token = model.lm_head(h.last_hidden_state[:, -1, :]).argmax(dim=-1, keepdim=True)
            lat.append((time.perf_counter() - t0) * 1000)
        raw = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        if "}" in raw:
            raw = raw[:raw.index("}") + 1]
        norm = hg.parse_location(raw)
        pt = hg.location_pixels(norm, image.size) if norm is not None else None
        x1, y1, x2, y2 = rec["bbox"]
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        row = {"id": rec["id"], "text": text, "raw": raw, "pred_point_px": pt, "box_px": rec["bbox"]}
        if pt is not None:
            x, y = pt
            s_hit = x1 <= x <= x2 and y1 <= y <= y2
            b_hit = x1 - 4 <= x <= x2 + 4 and y1 - 4 <= y <= y2 + 4
            e = math.hypot(x - cx, y - cy)
            strict += int(s_hit); hits += int(b_hit); cen += int(e <= 24); errs.append(e)
            row.update({"strict": bool(s_hit), "bbox": bool(b_hit), "center": e <= 24, "err": round(e, 2)})
        else:
            errs.append(1e6)
        samples.append(row)
        if (i + 1) % 20 == 0:
            print("done", i + 1, "/", len(rows), "strict", strict, "bbox", hits, "cen", cen, flush=True)
    errs.sort(); lat.sort()
    summary = {"records": len(rows), "bbox_hit": hits, "center_hit": cen, "strict_bbox_hit": strict,
               "median_center_err_px": round(errs[len(errs) // 2], 2),
               "p50_ms": round(lat[len(lat) // 2], 1), "tokens": args.tokens, "samples": samples}
    print(json.dumps({k: v for k, v in summary.items() if k != "samples"}, indent=2))
    Path(args.out).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
