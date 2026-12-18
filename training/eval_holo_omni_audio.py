"""Evaluate target-slot Holo Omni audio adapter (Whisper decoder hidden features)."""
from __future__ import annotations
import argparse, json, math, os, re, sys, time
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "NO")
REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import torch
from PIL import Image
from transformers import (AutoProcessor, Qwen3_5ForConditionalGeneration, WhisperProcessor,
                          WhisperForConditionalGeneration)
import openskydive.holo_grounding as hg
from training.holo_omni_common import (
    AudioProjector, encode_audio_frames, load_tts_map, normalize_transcript, read_16k_mono, resample_features,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--base-model", default="", help="override model dir (e.g. base Holo for pretrained projector)")
    p.add_argument("--projector-file", default="", help="override path to audio_projector.pt metadata")
    p.add_argument("--test-records", required=True)
    p.add_argument("--test-wav-dir", required=True)
    p.add_argument("--test-tts-tsv", default="")
    p.add_argument("--data", default="")
    p.add_argument("--whisper", default="")
    p.add_argument("--out", required=True)
    p.add_argument("--max-records", type=int, default=0)
    p.add_argument("--max-new-tokens", type=int, default=24)
    p.add_argument("--oracle", action="store_true")
    p.add_argument("--load-4bit", action="store_true")
    p.add_argument("--decoder-frames", action="store_true", help="force decoder-hidden feature path")
    args = p.parse_args()
    device = torch.device("cuda")
    meta_path = Path(args.projector_file) if args.projector_file else Path(args.model) / "audio_projector.pt"
    meta = torch.load(meta_path, map_location="cpu", weights_only=True)
    if meta.get("layout") != "target_slot_audio":
        raise ValueError(f"expected target_slot_audio layout, got {meta.get('layout')}")
    model_dir = Path(args.base_model) if args.base_model else Path(args.model)
    whisper_dir = args.whisper or meta["whisper"]
    image_max_pixels = int(meta.get("image_max_pixels", 1048576))
    placeholder_id = int(meta["placeholder_id"])
    audio_kind = meta.get("audio_kind", "whisper_decoder_hidden")
    fixed_audio_tokens = int(meta.get("audio_tokens", 0) or 0)
    proc = AutoProcessor.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    hg.configure_image_pixels(proc, image_max_pixels)
    load_kw = dict(dtype=torch.bfloat16, attn_implementation="sdpa",
                   local_files_only=True, trust_remote_code=False, use_safetensors=True)
    if args.load_4bit:
        from transformers import BitsAndBytesConfig
        load_kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True, llm_int8_skip_modules=[".*visual.*", "lm_head"],
        )
        load_kw["device_map"] = {"": 0}
        model = Qwen3_5ForConditionalGeneration.from_pretrained(model_dir, **load_kw).eval()
    else:
        model = Qwen3_5ForConditionalGeneration.from_pretrained(model_dir, **load_kw).to(device).eval()
    projector = AudioProjector(768, int(model.config.text_config.hidden_size)).to(device)
    projector.load_state_dict(meta["projector"])
    projector.eval()
    wproc = WhisperProcessor.from_pretrained(whisper_dir, local_files_only=True)
    wtok = wproc.tokenizer
    if audio_kind == "whisper_decoder_hidden":
        wmodel = WhisperForConditionalGeneration.from_pretrained(
            whisper_dir, local_files_only=True, dtype=torch.bfloat16
        ).to(device).eval()
        special = wtok.convert_tokens_to_ids([
            "<|startoftranscript|>", "<|en|>", "<|transcribe|>", "<|notimestamps|>"
        ])
        eot = wtok.convert_tokens_to_ids("<|endoftext|>")
    else:
        from transformers import WhisperModel
        wmodel = WhisperModel.from_pretrained(
            whisper_dir, local_files_only=True, dtype=torch.bfloat16
        ).to(device).eval()

    def wav_to_feats(wav_path: Path):
        wav, _ = read_16k_mono(wav_path)
        feats = wproc.feature_extractor(wav, sampling_rate=16000, return_tensors="pt").input_features
        return feats.to(device=device, dtype=wmodel.dtype), len(wav) / 16000.0

    def extract_audio(wav_path: Path, oracle_text: str):
        feats_d, dur = wav_to_feats(wav_path)
        if audio_kind == "whisper_decoder_hidden":
            t = time.perf_counter()
            if args.oracle:
                text = normalize_transcript(oracle_text)
            else:
                with torch.inference_mode():
                    ids = wmodel.generate(feats_d, max_new_tokens=48, language="en", task="transcribe")
                text = normalize_transcript(wproc.batch_decode(ids, skip_special_tokens=True)[0])
            text_ids = wtok(text, add_special_tokens=False).input_ids
            if not text_ids:
                return None, text, 0.0
            dec = torch.tensor([special + list(text_ids) + [eot]], dtype=torch.long, device=device)
            with torch.inference_mode():
                out = wmodel(input_features=feats_d, decoder_input_ids=dec,
                             use_cache=False, output_hidden_states=True)
            h = out.decoder_hidden_states[-1][0, 4:4 + len(text_ids)].detach().to(torch.bfloat16)
            ms = (time.perf_counter() - t) * 1000
            return h, text, ms
        else:
            t = time.perf_counter()
            h = encode_audio_frames(wmodel, wproc, wav_path, device)
            return h, "", (time.perf_counter() - t) * 1000

    rows = [json.loads(l) for l in Path(args.test_records).read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.max_records:
        rows = rows[:args.max_records]
    tts_map = load_tts_map(args.test_tts_tsv) if args.test_tts_tsv and Path(args.test_tts_tsv).exists() else {}
    data_root = Path(args.data); wav_dir = Path(args.test_wav_dir)
    image_id = int(proc.image_token_id)
    tokenizer = proc.tokenizer
    im_end_id = int(tokenizer.convert_tokens_to_ids("<|im_end|>"))
    eos_ids = set()
    gc = getattr(model.generation_config, "eos_token_id", None)
    if isinstance(gc, (list, tuple)):
        eos_ids.update(int(v) for v in gc if v is not None)
    elif gc is not None:
        eos_ids.add(int(gc))
    if tokenizer.eos_token_id is not None:
        eos_ids.add(int(tokenizer.eos_token_id))
    if im_end_id >= 0:
        eos_ids.add(im_end_id)
    hits = cen = strict = 0
    errs = []; lat_ms = []; asr_ms = []; prefill_ms = []; decode_ms = []
    samples = []
    for i, rec in enumerate(rows):
        img_path = Path(rec["image"])
        if not img_path.is_absolute() and args.data:
            img_path = data_root / img_path
        with Image.open(img_path) as im:
            image = im.convert("RGB")
        t0 = time.perf_counter()
        oracle_text = tts_map.get(rec["id"], rec.get("instruction", ""))
        audio_raw, text, at = extract_audio(wav_dir / f"{rec['id']}.wav", oracle_text)
        asr_ms.append(at)
        if audio_raw is None:
            errs.append(1e6)
            samples.append({"id": rec["id"], "text": text, "raw": "", "pred_point_px": None,
                            "box_px": rec["bbox"], "strict": False, "bbox": False})
            continue
        with torch.inference_mode():
            if fixed_audio_tokens > 0:
                audio_raw = resample_features(audio_raw, fixed_audio_tokens)
            audio_emb = projector(audio_raw.to(device=device, dtype=torch.float32))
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
            audio_ids = torch.full((1, ta), placeholder_id, dtype=ids.dtype, device=device)
            aug_ids = torch.cat([prefix_ids, audio_ids, suffix_ids], dim=1)
            aug_mm = torch.cat([prefix_mm, torch.zeros((1, ta), dtype=prefix_mm.dtype, device=device), suffix_mm], dim=1)
            aug_attn = torch.ones_like(aug_ids)
            vis_pos, rope_deltas = model.model.get_rope_index(
                aug_ids, image_grid_thw=prompt["image_grid_thw"],
                attention_mask=aug_attn, mm_token_type_ids=aug_mm,
            )
            embeds = model.get_input_embeddings()
            inputs_embeds = torch.cat([
                embeds(prefix_ids), audio_emb.unsqueeze(0).to(dtype=torch.bfloat16), embeds(suffix_ids)
            ], dim=1)
            t_pre = time.perf_counter()
            out = model(
                input_ids=aug_ids, inputs_embeds=inputs_embeds, attention_mask=aug_attn,
                mm_token_type_ids=aug_mm, pixel_values=prompt["pixel_values"],
                image_grid_thw=prompt["image_grid_thw"], position_ids=vis_pos,
                cache=None, use_cache=True, logits_to_keep=1,
            )
            prefill_ms.append((time.perf_counter() - t_pre) * 1000)
            cache = out.cache
            model.model.rope_deltas = rope_deltas
            next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            gen_ids = []
            attn = aug_attn
            t_dec = time.perf_counter()
            for step in range(int(args.max_new_tokens)):
                tok = int(next_token.item())
                if tok in eos_ids:
                    break
                gen_ids.append(tok)
                if "}" in tokenizer.decode(gen_ids, skip_special_tokens=True):
                    break
                attn = torch.cat([attn, torch.ones((1, 1), dtype=attn.dtype, device=device)], dim=1)
                text_pos = attn.long().sum(-1, keepdim=True) - 1
                next_pos = text_pos + rope_deltas
                pos = next_pos.view(1, 1, 1).expand(3, 1, 1)
                h = model.model.language_model(
                    input_ids=next_token, attention_mask=attn, position_ids=pos,
                    cache=cache, use_cache=True,
                )
                logits = model.lm_head(h.last_hidden_state[:, -1, :])
                next_token = logits.argmax(dim=-1, keepdim=True)
            decode_ms.append((time.perf_counter() - t_dec) * 1000)
        raw = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        if "}" in raw:
            raw = raw[:raw.index("}") + 1]
        total = (time.perf_counter() - t0) * 1000
        lat_ms.append(total)
        norm = hg.parse_location(raw)
        pt = hg.location_pixels(norm, image.size) if norm is not None else None
        x1, y1, x2, y2 = rec["bbox"]
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        row = {"id": rec["id"], "text": text, "raw": raw, "pred_point_px": pt, "box_px": rec["bbox"],
               "screen_size": rec["screen_size"], "latency_ms": round(total, 1)}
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
        if (i + 1) % 10 == 0:
            print("done", i + 1, "/", len(rows), "strict", strict, "bbox", hits, "cen", cen,
                  "last", raw[:50], round(total, 1), flush=True)
    errs.sort(); lat_ms.sort()
    summary = {
        "records": len(rows), "bbox_hit": hits, "center_hit": cen, "strict_bbox_hit": strict,
        "median_center_err_px": round(errs[len(errs) // 2], 2),
        "p50_ms": round(lat_ms[len(lat_ms) // 2], 1),
        "p95_ms": round(lat_ms[int(.95 * len(lat_ms)) - 1], 1),
        "audio_p50_ms": round(sorted(asr_ms)[len(asr_ms) // 2], 1),
        "prefill_p50_ms": round(sorted(prefill_ms)[len(prefill_ms) // 2], 1),
        "decode_p50_ms": round(sorted(decode_ms)[len(decode_ms) // 2], 1),
        "oracle": args.oracle,
        "samples": samples,
    }
    print(json.dumps({k: v for k, v in summary.items() if k != "samples"}, indent=2))
    Path(args.out).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
