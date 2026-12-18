"""Live latency/accuracy evaluation of the real-backbone grounding head.

Runs processor -> Qwen2.5-Omni Thinker forward (prompt only) -> GroundingHead
decode for each record in an evaluation JSONL, measuring end-to-end per-request
latency and recording bbox/center hits.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAINING_DIR = Path(__file__).resolve().parent
for _p in (REPO_ROOT, TRAINING_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from omni_common import build_messages, canonical_grounding_record  # noqa: E402
from openskydive.omni_images import configure_image_pixels, omni_image_token_id  # noqa: E402

try:
    import torch
    from grounding_head import (
        build_ensemble_from_checkpoints,
        decode,
        extract_prompt_features,
        make_head,
        point_hit,
        prepare_grounding_backbone,
    )
    from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration
except Exception as _exc:  # noqa: BLE001
    torch = None  # type: ignore[assignment]
    _IMPORT_ERROR = _exc
else:
    _IMPORT_ERROR = None


def pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    return round(s[min(len(s) - 1, max(0, int(round((len(s) - 1) * p))))], 1)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head", required=True, help="Checkpoint path or comma-separated checkpoints for ensemble")
    parser.add_argument("--data", required=True)
    parser.add_argument("--eval-file", required=True)
    parser.add_argument("--model", default="", help="Override backbone model from checkpoint")
    parser.add_argument("--image-max-pixels", type=int, default=0)
    parser.add_argument("--max-records", type=int, default=0)
    parser.add_argument("--bbox-margin", type=float, default=4.0)
    parser.add_argument("--center-tol", type=float, default=24.0)
    parser.add_argument("--out", default="")
    args = parser.parse_args(argv)
    if _IMPORT_ERROR is not None:
        print(f"missing deps: {_IMPORT_ERROR}", file=sys.stderr)
        return 2
    data_dir = Path(args.data).resolve()
    records = [canonical_grounding_record(json.loads(l))
               for l in Path(args.eval_file).read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.max_records:
        records = records[: args.max_records]
    if args.out and Path(args.out).resolve() in {Path(args.head).resolve(), Path(args.eval_file).resolve()}:
        parser.error("--out must differ from the checkpoint and input file")
    if not records:
        parser.error("no evaluation records")
    head_paths = [part.strip() for part in str(args.head).split(",") if part.strip()]
    if not head_paths:
        parser.error("--head cannot be empty")
    ckpts = [torch.load(path, map_location="cpu", weights_only=True) for path in head_paths]
    first_ckpt = ckpts[0]
    model_path = args.model or first_ckpt.get("model", "training/cache/Qwen2.5-Omni-3B")
    max_pixels = args.image_max_pixels or int(first_ckpt.get("image_max_pixels", 262144))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if len(ckpts) == 1:
        head = make_head(
            str(first_ckpt.get("arch", "v1")), int(first_ckpt["hidden_size"]),
            latent=int(first_ckpt.get("latent", 128)), heads=int(first_ckpt.get("heads", 4)),
            dropout=float(first_ckpt.get("dropout", 0.0)),
            patch_hidden_size=first_ckpt.get("patch_hidden_size"),
        ).to(device)
        head.load_state_dict(first_ckpt["state_dict"])
        head.eval()
        patch_layers = first_ckpt.get("patch_layers")
    else:
        head, patch_layers, _ = build_ensemble_from_checkpoints(ckpts, device=device)
    processor = Qwen2_5OmniProcessor.from_pretrained(model_path)
    configure_image_pixels(processor, int(max_pixels))
    thinker = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa", low_cpu_mem_usage=True
    )
    model = prepare_grounding_backbone(thinker, include_audio=any(r.get("audio") for r in records)).to(device)
    del thinker
    merge_size = int(model.config.vision_config.spatial_merge_size)
    image_id = omni_image_token_id(processor, model.config)
    latencies: list[float] = []
    hits = center_hits = strict_hits = 0
    errs: list[float] = []
    samples: list[dict[str, Any]] = []
    for i, rec in enumerate(records):
        msgs = build_messages(rec, data_dir, include_target=False, compact=True)
        t0 = time.perf_counter()
        enc = processor.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt")
        enc.pop("token_type_ids", None)
        enc = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in enc.items()}
        for k, v in list(enc.items()):
            if torch.is_tensor(v) and v.is_floating_point():
                enc[k] = v.to(torch.bfloat16)
        with torch.inference_mode():
            query, patches, shape, text = extract_prompt_features(
                model, enc, image_id=image_id, merge_size=merge_size,
                patch_layers=patch_layers,
            )
            head_kwargs = {"text": text.to(torch.float32)} if (
                hasattr(head, "text_mix") or hasattr(head, "head_layers")
            ) else {}
            logits, offsets = head(query.to(torch.float32), patches.to(torch.float32), shape, **head_kwargs)
            # Complete GPU work before stopping the timer. A click needs CPU coordinates.
            point = decode(logits, offsets, shape)[0].cpu()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(latency_ms)
        sw, sh = (int(v) for v in rec["screen_size"])
        bbox = rec.get("bbox")
        if bbox:
            row = point_hit(point, bbox, (sw, sh), margin_px=args.bbox_margin, center_tol_px=args.center_tol)
            row["strict_bbox_hit"] = point_hit(point, bbox, (sw, sh), margin_px=0)["bbox_hit"]
            strict_hits += int(row["strict_bbox_hit"])
            hits += int(row["bbox_hit"])
            center_hits += int(row["center_hit"])
            errs.append(float(row["center_err_px"]))
        else:
            row = {"bbox_hit": False, "center_hit": False, "center_err_px": None}
        samples.append(
            {
                "id": rec.get("id"),
                "platform": rec.get("platform"),
                "instruction": rec.get("instruction") or rec.get("task"),
                "box_px": bbox,
                "screen_size": [sw, sh],
                "point_norm": [round(float(point[0]), 6), round(float(point[1]), 6)],
                "pred_point_px": row.get("x"),
                "pred_point_py": row.get("y"),
                "bbox_hit": row.get("bbox_hit"),
                "strict_bbox_hit": row.get("strict_bbox_hit", False),
                "center_hit": row.get("center_hit"),
                "center_err_px": row.get("center_err_px"),
                "latency_ms": round(latency_ms, 1),
            }
        )
        del enc, query, patches, text, logits, offsets, point
        if (i + 1) % 10 == 0 or i + 1 == len(records):
            print(f"record {i+1}/{len(records)} bbox_hit={hits} center_hit={center_hits} last={latency_ms:.1f}ms", flush=True)
    n = max(1, len(records))
    summary: dict[str, Any] = {
        "head": args.head,
        "model": model_path,
        "image_max_pixels": int(max_pixels),
        "records": len(records),
        "bbox_hit": hits,
        "strict_bbox_hit": strict_hits,
        "strict_bbox_hit_rate": round(strict_hits / n, 4),
        "bbox_hit_rate": round(hits / n, 4),
        "bbox_margin_px": args.bbox_margin,
        "center_hit": center_hits,
        "center_hit_rate": round(center_hits / n, 4),
        "center_tolerance_px": args.center_tol,
        "mean_center_err_px": round(statistics.mean(errs), 2) if errs else None,
        "median_center_err_px": round(statistics.median(errs), 2) if errs else None,
        "avg_latency_ms": round(statistics.mean(latencies), 1) if latencies else 0.0,
        "p50_latency_ms": pct(latencies, 0.5),
        "p95_latency_ms": pct(latencies, 0.95),
        "max_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else 0.0,
        "samples": samples,
        "timestamp": time.time(),
    }
    print("SUMMARY", {k: summary[k] for k in ("records", "bbox_hit_rate", "center_hit_rate", "avg_latency_ms", "p50_latency_ms", "p95_latency_ms", "mean_center_err_px", "max_vram_gb")})
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print("written", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
