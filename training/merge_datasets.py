"""Merge multiple OpenSkydive JSONL dataset directories into one.

Copies media into the destination (content-addressed), keeps train/eval splits
and namespace-collision-free task IDs, and writes train.jsonl / eval.jsonl /
meta.json compatible with train_lora.py and evaluate_omni.py.

Example:
    python training/merge_datasets.py training/data/virtual_v2 training/data/videocua_sample \
        --out training/data/mixed_omni_vla
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _select_balanced(records: list[dict[str, Any]], limit: int | None) -> list[dict[str, Any]]:
    """Round-robin select records across source datasets up to *limit*."""
    if not limit or limit >= len(records):
        return records
    buckets: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        buckets.setdefault(str(r.get("source_dataset", "?")), []).append(r)
    keys = sorted(buckets)
    out: list[dict[str, Any]] = []
    while len(out) < limit:
        progressed = False
        for k in keys:
            if buckets[k] and len(out) < limit:
                out.append(buckets[k].pop(0))
                progressed = True
        if not progressed:
            break
    return out


def merge(dirs: list[Path], out: Path, *, max_train: int = 0, max_eval: int = 0) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    copied: dict[tuple[str, str], str] = {}
    used_task_ids: set[str] = set()
    combined: list[dict[str, Any]] = []

    def copy_media(src: Path, subdir: str) -> str:
        key = (subdir, str(src))
        if key in copied:
            return copied[key]
        if not src.exists():
            return src.name
        data = src.read_bytes()
        digest = hashlib.sha1(data).hexdigest()[:16]
        rel = f"{subdir}/{digest}{src.suffix.lower()}"
        dest = out / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            dest.write_bytes(data)
        copied[key] = rel
        return rel

    for di, d in enumerate(dirs):
        for split in ("train", "eval"):
            for rec in load_jsonl(d / f"{split}.jsonl"):
                r = dict(rec)
                # Preserve provenance and make task IDs collision-free.
                r["source_dataset"] = d.name
                tid = str(r.get("task_id") or r.get("id") or f"d{di}_{len(combined)}")
                if tid in used_task_ids:
                    tid = f"{d.name}:{tid}"
                # ensure uniqueness even if two datasets share a task id
                base_tid = tid
                k = 1
                while tid in used_task_ids:
                    k += 1
                    tid = f"{base_tid}#{k}"
                used_task_ids.add(tid)
                r["task_id"] = tid
                for field in ("image", "prev_image"):
                    if r.get(field):
                        r[field] = copy_media(d / r[field], "images")
                if r.get("audio"):
                    r["audio"] = copy_media(d / r["audio"], "audio")
                r["split"] = split
                combined.append(r)

    train_all = [r for r in combined if r["split"] == "train"]
    eval_all = [r for r in combined if r["split"] == "eval"]
    train = _select_balanced(train_all, max_train) if max_train else train_all
    evals = _select_balanced(eval_all, max_eval) if max_eval else eval_all
    (out / "train.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train) + ("\n" if train else ""), encoding="utf-8")
    (out / "eval.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in evals) + ("\n" if evals else ""), encoding="utf-8")
    meta = {
        "name": "openskydive-merged",
        "sources": [{"dir": str(d), "train": len(load_jsonl(d / "train.jsonl")), "eval": len(load_jsonl(d / "eval.jsonl"))} for d in dirs],
        "train_records": len(train),
        "eval_records": len(evals),
        "source_train_records": len(train_all),
        "source_eval_records": len(eval_all),
        "chunk_records": sum(1 for r in combined if r.get("target_kind") == "chunk"),
        "prev_frame_records": sum(1 for r in combined if r.get("prev_image")),
        "audio_records": sum(1 for r in combined if r.get("audio")),
        "unique_task_ids": len(used_task_ids),
        "image_files": len(list((out / "images").glob("*"))) if (out / "images").exists() else 0,
        "audio_files": len(list((out / "audio").glob("*"))) if (out / "audio").exists() else 0,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", help="Dataset directories to merge")
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-train", type=int, default=0, help="Round-robin cap on train records across sources")
    parser.add_argument("--max-eval", type=int, default=0, help="Round-robin cap on eval records across sources")
    parser.add_argument("--clean", action="store_true", default=True)
    args = parser.parse_args()
    out = Path(args.out)
    if args.clean and out.exists():
        shutil.rmtree(out)
    meta = merge([Path(d) for d in args.datasets], out, max_train=args.max_train, max_eval=args.max_eval)
    print(json.dumps(meta, indent=2, ensure_ascii=False))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        from check_dataset import check_dataset

        report, errors = check_dataset(out)
        if errors:
            print(f"validation errors: {len(errors)}")
            for e in errors[:10]:
                print(" -", e)
            return 1
        print("✓ merged dataset valid (check_dataset)")
    except Exception as exc:  # noqa: BLE001
        print(f"check_dataset skipped: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
