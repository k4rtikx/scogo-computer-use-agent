"""Evaluate the Whisper-small ASR + Holo locator audio-to-point pipeline.

The frozen ASR transcript replaces the text target in Holo's native prompt;
this is the strong modular audio baseline for the native audio-adapter work.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import torch
from PIL import Image
from transformers import WhisperForConditionalGeneration, WhisperProcessor
import openskydive.holo_grounding as hg
from openskydive.holo_grounding import HoloLocator, location_pixels
from training.holo_omni_common import normalize_transcript, read_16k_mono


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--holo-model", required=True)
    p.add_argument("--whisper", required=True)
    p.add_argument("--test-records", required=True)
    p.add_argument("--test-wav-dir", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--force-graph", action="store_true")
    p.add_argument("--max-records", type=int, default=0)
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.force_graph:
        hg._cache_argument = lambda *a, **k: "cache"
    wproc = WhisperProcessor.from_pretrained(args.whisper, local_files_only=True)
    wmodel = WhisperForConditionalGeneration.from_pretrained(
        args.whisper, local_files_only=True, dtype=torch.bfloat16
    ).to(device).eval()
    holo = HoloLocator(str(args.holo_model), use_graph=True)

    def transcribe(wav_path: Path):
        wav, _ = read_16k_mono(wav_path)
        feats = wproc.feature_extractor(wav, sampling_rate=16000, return_tensors="pt").input_features
        feats = feats.to(device=device, dtype=wmodel.dtype)
        t = time.perf_counter()
        with torch.inference_mode():
            ids = wmodel.generate(feats, max_new_tokens=48, language="en", task="transcribe")
        text = wproc.batch_decode(ids, skip_special_tokens=True)[0].strip()
        return text, (time.perf_counter() - t) * 1000

    rows = [json.loads(l) for l in Path(args.test_records).read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.max_records:
        rows = rows[:args.max_records]
    data_root = Path(args.data)
    wav_dir = Path(args.test_wav_dir)
    hits = cen = strict = 0
    errs: list[float] = []
    asr_ms: list[float] = []
    holo_ms: list[float] = []
    total_ms: list[float] = []
    samples = []
    for i, rec in enumerate(rows):
        t0 = time.perf_counter()
        transcript, at = transcribe(wav_dir / f"{rec['id']}.wav")
        target = normalize_transcript(transcript)
        img_path = Path(rec["image"])
        if not img_path.is_absolute():
            img_path = data_root / img_path
        with Image.open(img_path) as im:
            image = im.convert("RGB")
        t1 = time.perf_counter()
        norm = holo.locate(image, target) if target else None
        ht = (time.perf_counter() - t1) * 1000
        tt = (time.perf_counter() - t0) * 1000
        asr_ms.append(at); holo_ms.append(ht); total_ms.append(tt)
        pt = location_pixels(norm, image.size) if norm is not None else None
        x1, y1, x2, y2 = rec["bbox"]
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        row = {"id": rec["id"], "transcript": transcript, "target": target,
               "pred_point_px": pt, "box_px": rec["bbox"], "screen_size": rec["screen_size"],
               "asr_ms": round(at, 1), "holo_ms": round(ht, 1), "total_ms": round(tt, 1)}
        if pt is not None:
            x, y = pt
            s_hit = x1 <= x <= x2 and y1 <= y <= y2
            b_hit = x1 - 4 <= x <= x2 + 4 and y1 - 4 <= y <= y2 + 4
            e = math.hypot(x - cx, y - cy)
            strict += int(s_hit); hits += int(b_hit); cen += int(e <= 24); errs.append(e)
            row.update({"strict": s_hit, "bbox": b_hit, "center": e <= 24, "err": round(e, 2)})
        else:
            errs.append(1e6)
        samples.append(row)
        if (i + 1) % 20 == 0:
            print(f"done {i+1}/{len(rows)} strict={strict} bbox={hits} center={cen}", flush=True)
    errs.sort(); total_ms.sort(); asr_ms.sort(); holo_ms.sort()
    summary = {
        "records": len(rows), "bbox_hit": hits, "center_hit": cen, "strict_bbox_hit": strict,
        "median_center_err_px": round(errs[len(errs) // 2], 2),
        "asr_p50_ms": round(asr_ms[len(asr_ms) // 2], 1),
        "holo_p50_ms": round(holo_ms[len(holo_ms) // 2], 1),
        "total_p50_ms": round(total_ms[len(total_ms) // 2], 1),
        "total_p95_ms": round(total_ms[int(.95 * len(total_ms)) - 1], 1),
        "samples": samples,
    }
    print(json.dumps({k: v for k, v in summary.items() if k != "samples"}, indent=2))
    Path(args.out).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
