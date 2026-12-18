"""Pretrain Holo audio projector to map Whisper decoder hidden states to Qwen text embeddings.

For each TTS record:
  H = frozen Whisper decoder hidden states for the transcript tokens (Lw, 768)
  E = frozen Qwen/Holo input embeddings for the transcript tokens (Lq, 1024)
Both sequences are linearly resampled to K tokens; the AudioProjector is trained
with MSE (+ cosine) so projected audio tokens live in the language embedding space.
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "NO")
REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import torch
import torch.nn.functional as F
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
from training.holo_omni_common import AudioProjector, load_tts_map, normalize_transcript, resample_features


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=str(REPO / "training/cache/Holo-3.1-0.8B"))
    p.add_argument("--records", required=True)
    p.add_argument("--tts-tsv", required=True)
    p.add_argument("--feature-cache", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--whisper", default="")
    p.add_argument("--image-max-pixels", type=int, default=1048576)
    p.add_argument("--placeholder-id", type=int, default=64)
    p.add_argument("--tokens", type=int, default=8)
    p.add_argument("--audio-kind", default="whisper_decoder_hidden",
                   choices=["whisper_frames", "whisper_decoder_hidden"])
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--max-records", type=int, default=0)
    p.add_argument("--load-4bit", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    features = torch.load(args.feature_cache, map_location="cpu", weights_only=True)
    text_map = load_tts_map(Path(args.tts_tsv))
    records = [json.loads(l) for l in Path(args.records).read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.max_records:
        records = records[:args.max_records]
    proc = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    tokenizer = proc.tokenizer
    load_kw = dict(dtype=torch.bfloat16, attn_implementation="sdpa",
                   local_files_only=True, use_safetensors=True)
    if args.load_4bit:
        from transformers import BitsAndBytesConfig
        load_kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True, llm_int8_skip_modules=[".*visual.*", "lm_head"],
        )
        load_kw["device_map"] = {"": 0}
        model = Qwen3_5ForConditionalGeneration.from_pretrained(args.model, **load_kw).eval()
    else:
        model = Qwen3_5ForConditionalGeneration.from_pretrained(args.model, **load_kw).to(device).eval()
    embed = model.get_input_embeddings()
    pairs = []
    for rec in records:
        text = normalize_transcript(text_map.get(rec["id"], ""))
        if not text or rec["id"] not in features:
            continue
        q_ids = tokenizer(text, add_special_tokens=False).input_ids
        if not q_ids:
            continue
        h = features[rec["id"]].to(device=device, dtype=torch.float32)
        with torch.no_grad():
            e = embed(torch.tensor(q_ids, device=device).unsqueeze(0))[0].float()
        h = resample_features(h, args.tokens).float()
        e = resample_features(e, args.tokens).float()
        pairs.append((h, e))
    print("pairs", len(pairs), "tokens", args.tokens, flush=True)
    H = torch.stack([p[0] for p in pairs]).to(device)
    E = torch.stack([p[1] for p in pairs]).to(device)
    projector = AudioProjector(H.shape[-1], int(model.config.text_config.hidden_size)).to(device)
    opt = torch.optim.AdamW(projector.parameters(), lr=args.lr, weight_decay=1e-4)
    n = H.shape[0]
    batch = 128
    t0 = time.time()
    for epoch in range(1, int(args.epochs) + 1):
        perm = torch.randperm(n, device=device)
        tot = 0.0; cos_tot = 0.0; cnt = 0
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            hb = H[idx]; eb = E[idx]
            pred = projector(hb)
            mse = F.mse_loss(pred, eb)
            cos = 1.0 - F.cosine_similarity(pred, eb, dim=-1).mean()
            loss = mse + 0.1 * cos
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(mse.detach()) * len(idx)
            cos_tot += float(cos.detach()) * len(idx)
            cnt += len(idx)
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(f"epoch {epoch}/{args.epochs} mse={tot/cnt:.5f} cos={1-cos_tot/cnt:.4f} elapsed={time.time()-t0:.0f}s", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {"projector": projector.state_dict(), "tokens": args.tokens,
            "audio_tokens": args.tokens, "layout": "target_slot_audio",
            "audio_kind": args.audio_kind, "whisper": args.whisper,
            "image_max_pixels": int(args.image_max_pixels),
            "placeholder_id": int(args.placeholder_id),
            "mse": tot / cnt, "cos": 1 - cos_tot / cnt}
    torch.save(meta, out)
    print("saved", out, flush=True)


if __name__ == "__main__":
    main()
