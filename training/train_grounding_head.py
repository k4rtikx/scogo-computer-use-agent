"""Train and evaluate a real-backbone grounding head with intra-cell offsets.

Pipeline:
1. Optionally extract frozen Qwen2.5-Omni Thinker last-layer hidden states for
   each screenshot+instruction prompt (prompt only; no answer tokens) and cache
   ``query`` (last prompt token), current-frame visual patch states, grid shape,
   and normalized target box in shards.
2. Train a small ``GroundingHead`` (region classification + continuous offset
   inside the selected visual cell) on GroundCUA train records.
3. Validate on a screenshot-grouped train split and test on a held-out
   evaluation JSONL (e.g. GroundCUA strat120) with bbox-hit / center-hit /
   center-error metrics and the grid-center geometric upper bound for context.

Example::

    python training/train_grounding_head.py \
      --model training/cache/Qwen2.5-Omni-3B \
      --data /path/to/groundcua_v3 \
      --train-file train.jsonl \
      --test-file /path/to/groundcua_eval_strat120.jsonl \
      --cache-dir /tmp/grounding_head_cache \
      --output /tmp/grounding_head_v1.pt \
      --results /tmp/grounding_head_v1.json \
      --image-max-pixels 262144 --epochs 12 --batch-size 64 --lr 2e-3
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import statistics
import sys
import threading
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
    from grounding_head import (  # noqa: E402
        GroundingHead,
        bbox_to_normalized,
        cells,
        current_frame,
        decode,
        extract_prompt_features,
        make_head,
        point_hit,
        prepare_grounding_backbone,
        spatial_loss,
    )
except Exception as _exc:  # noqa: BLE001
    torch = None  # type: ignore[assignment]
    _IMPORT_ERROR = _exc
else:
    _IMPORT_ERROR = None


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class ProgressMonitor(threading.Thread):
    """Daemon monitor for extraction/training progress and stalled/finite checks."""

    def __init__(self, status_path: Path, alerts_path: Path, *, interval: float = 5.0, stale_s: float = 300.0):
        super().__init__(name="grounding-head-monitor", daemon=True)
        self.status_path = status_path
        self.alerts_path = alerts_path
        self.interval = interval
        self.stale_s = stale_s
        self._lock = threading.Lock()
        self._state: dict[str, Any] = {"stage": "init", "updated_at": time.time()}
        self._stop_event = threading.Event()
        self._keys: set[str] = set()
        status_path.parent.mkdir(parents=True, exist_ok=True)
        alerts_path.parent.mkdir(parents=True, exist_ok=True)
        alerts_path.write_text("", encoding="utf-8")
        self._write()

    def update(self, **fields: Any) -> None:
        with self._lock:
            self._state.update(fields)
            self._state["updated_at"] = time.time()
            payload = dict(self._state)
            self._write_payload(payload)
            self._check(payload)

    def _write_payload(self, payload: dict[str, Any]) -> None:
        tmp = self.status_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.status_path)

    def _write(self) -> None:
        with self._lock:
            payload = dict(self._state)
        self._write_payload(payload)

    def _alert(self, code: str, message: str, key: str) -> None:
        if key in self._keys:
            return
        self._keys.add(key)
        row = {"code": code, "message": message, "time": time.time()}
        with self.alerts_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _check(self, payload: dict[str, Any]) -> None:
        loss = payload.get("loss")
        try:
            if loss is not None and not math.isfinite(float(loss)):
                self._alert("nonfinite_loss", f"non-finite loss at {payload.get('stage')}", f"loss:{payload.get('stage')}:{payload.get('step')}")
        except (TypeError, ValueError):
            self._alert("nonfinite_loss", f"invalid loss {loss!r}", f"loss-invalid:{payload.get('stage')}")

    def run(self) -> None:
        while not self._stop_event.wait(self.interval):
            with self._lock:
                payload = dict(self._state)
                now = time.time()
                updated = float(payload.get("updated_at") or now)
                if not payload.get("done_flag") and now - updated > self.stale_s:
                    stage = payload.get("stage")
                    self._alert("stalled", f"no progress for {round(now - updated)}s at {stage}",
                                f"stalled:{stage}:{payload.get('done')}")
                    payload["stalled_s"] = round(now - updated)
                payload["heartbeat_at"] = now
                self._write_payload(payload)

    def stop(self) -> None:
        self._stop_event.set()
        if self.is_alive():
            self.join()


# ----------------------------------------------------------------- extraction
SHARD_SIZE = 100


def _prepare_records(records: list[dict[str, Any]], split: str) -> list[dict[str, Any]]:
    valid = []
    for rec in records:
        try:
            rec = canonical_grounding_record(rec)
            sw, sh = (int(v) for v in rec["screen_size"])
            box = bbox_to_normalized(rec.get("bbox"), sw, sh)
            task = rec.get("task") or rec.get("instruction")
            if not (rec.get("image") and task and rec.get("id")):
                raise ValueError("missing image, task or id")
            valid.append({**rec, "task": task, "_box_norm": box, "_screen": [sw, sh]})
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            log(f"skip invalid {split} record {rec.get('id')}: {exc}")
    if not valid:
        raise ValueError(f"no valid {split} records")
    return valid


def _parse_layers(value: str | list[int] | None) -> list[int]:
    if isinstance(value, (list, tuple)):
        layers = [int(v) for v in value]
    else:
        text = str(value or "").replace(" ", "")
        layers = [int(part) for part in text.split(",") if part]
    if not layers:
        raise ValueError("patch layer list must not be empty")
    if len(set(layers)) != len(layers):
        raise ValueError("patch layer list contains duplicates")
    return layers


def _cache_key(records: list[dict[str, Any]], data_dir: Path, model: str, max_pixels: int,
               media: dict[Path, str], *, text_max_tokens: int = 96,
               use_prefix_cache: bool = True, patch_layers: list[int] | None = None) -> str:
    """Key each split by actual ordered inputs, prompt, labels and extractor settings."""
    digest = hashlib.sha256()
    layers = _parse_layers(patch_layers if patch_layers is not None else [-1])

    def add(value: Any) -> None:
        digest.update(json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8") + b"\n")

    model_dir = Path(model)
    add(["omni-last-v2-visual-prefix", SHARD_SIZE, max_pixels, str(model), int(text_max_tokens),
         bool(use_prefix_cache), layers])
    if model_dir.is_dir():
        add(str(model_dir.resolve()))
        for path in sorted(model_dir.iterdir()):
            if path.is_file() and path.suffix in {".json", ".jinja", ".txt", ".safetensors", ".bin", ".model"}:
                stat = path.stat()
                add([path.name, stat.st_size, stat.st_mtime_ns])
    for rec in records:
        messages = build_messages(rec, data_dir, include_target=False, compact=True)
        add([rec["id"], rec.get("platform"), rec.get("instruction"), rec["bbox"], rec["_screen"], messages])
        for name in ("prev_image", "image", "audio"):
            if rec.get(name):
                path = (data_dir / rec[name]).resolve()
                if path not in media:
                    media[path] = hashlib.sha256(path.read_bytes()).hexdigest()
                add(media[path])
    return digest.hexdigest()


def _shards(folder: Path, count: int) -> list[Path]:
    return [folder / f"shard_{i:05d}.pt" for i in range(0, count, SHARD_SIZE)]


def _read_features(folder: Path, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    features: list[dict[str, Any]] = []
    patches_by_image: dict[tuple[Any, Any, tuple[int, int]], Any] = {}
    for path in _shards(folder, len(records)):
        if not path.is_file():
            raise FileNotFoundError(f"missing feature shard {path}. Run extraction for these inputs first.")
        shard = torch.load(path, map_location="cpu", weights_only=True)
        expected = records[len(features):len(features) + SHARD_SIZE]
        if len(shard) != len(expected) or any(
            row["id"] != rec["id"] or row["image"] != rec["image"] or row["box_px"] != rec["bbox"]
            or row["screen_size"] != rec["_screen"] or row["box"] != rec["_box_norm"]
            for row, rec in zip(shard, expected)
        ):
            raise ValueError(f"misaligned feature shard {path}")
        for row, rec in zip(shard, expected):
            row["_screen_hash"] = rec["_screen_hash"]
            key = (row.get("image"), row.get("prev_image"), tuple(row.get("shape", ())))
            shared = patches_by_image.get(key)
            if shared is not None and shared.shape == row["patches"].shape:
                row["patches"] = shared
            else:
                patches_by_image[key] = row["patches"]
        features.extend(shard)
    return features


def _apply_patch_selection(features: list[dict[str, Any]], select_layers: list[int] | None = None):
    """Slice concatenated cached multi-layer patches to the requested layer subset."""
    if not features:
        return features, _parse_layers(select_layers if select_layers is not None else [-1])
    hidden_size = int(features[0]["query"].numel()) if torch is not None else 0
    first_stored = _parse_layers(features[0].get("patch_layers") or [-1])
    selected = _parse_layers(select_layers) if select_layers else list(first_stored)
    for row in features:
        stored = _parse_layers(row.get("patch_layers") or [-1])
        if any(layer not in stored for layer in selected):
            raise ValueError(f"requested patch layers {selected} not present in cached layers {stored}")
        expected_dim = hidden_size * len(stored)
        if row["patches"].size(-1) != expected_dim:
            raise ValueError(f"cached patches width {row['patches'].size(-1)} != {expected_dim}")
        if selected == stored:
            row["patch_layers"] = stored
            continue
        indices = [stored.index(layer) for layer in selected]
        parts = [row["patches"][:, idx * hidden_size:(idx + 1) * hidden_size] for idx in indices]
        row["patches"] = parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)
        row["patch_layers"] = list(selected)
    return features, selected


def _feature_dirs(args: argparse.Namespace, splits: dict[str, list[dict[str, Any]]],
                  data_dir: Path, cache_dir: Path) -> dict[str, Path]:
    media: dict[Path, str] = {}
    folders = {}
    for name, records in splits.items():
        key = _cache_key(
            records, data_dir, args.model, args.image_max_pixels, media,
            text_max_tokens=int(getattr(args, "text_max_tokens", 96)),
            use_prefix_cache=not bool(getattr(args, "no_prefix_cache", False)),
            patch_layers=_parse_layers(getattr(args, "extract_patch_layers", "-1")),
        )
        for row in records:
            row["_screen_hash"] = media[(data_dir / row["image"]).resolve()]
        folders[name] = cache_dir / name / key
        log(f"{name}: {len(records)} records, feature key {key[:12]}")
    if "test" in splits:
        test_hashes = {media[(data_dir / r["image"]).resolve()] for r in splits["test"]}
        for name in ("train", "extra"):
            shared = test_hashes & {media[(data_dir / r["image"]).resolve()] for r in splits.get(name, [])}
            if shared:
                log(f"WARNING: {len(shared)} identical screenshots appear in both {name} and test")
    return folders


def _split_features(valid: list[dict[str, Any]], data_dir: Path, features_dir: Path, *, model: Any,
                    processor: Any, device: Any, monitor: ProgressMonitor, split_name: str,
                    text_max_tokens: int = 96, use_prefix_cache: bool = True,
                    patch_layers: list[int] | None = None) -> None:
    """Extract features for one split into resumable shards."""
    features_dir.mkdir(parents=True, exist_ok=True)
    shard_size = SHARD_SIZE
    total = len(valid)
    merge_size = int(model.config.vision_config.spatial_merge_size)
    image_id = omni_image_token_id(processor, model.config)
    layers = _parse_layers(patch_layers if patch_layers is not None else [-1])
    prefix_state: dict[str, Any] = {}
    t0 = time.time()
    monitor.update(stage=f"extract:{split_name}", split=split_name, done=0, total=total,
                   shards=0, error=None, done_flag=False, elapsed_s=0.0, eta_min=None)
    written = 0
    for start in range(0, total, shard_size):
        shard_path = features_dir / f"shard_{start:05d}.pt"
        if shard_path.exists():
            written += 1
            monitor.update(stage=f"extract:{split_name}", split=split_name, done=min(total, start + shard_size),
                           total=total, shards=written, elapsed_s=round(time.time() - t0, 1),
                           eta_min=round((time.time() - t0) / max(1, min(total, start + shard_size)) * (total - min(total, start + shard_size)) / 60.0, 1))
            continue
        shard = []
        for rec in valid[start:start + shard_size]:
            data_dir_path = data_dir
            msgs = build_messages(rec, data_dir_path, include_target=False, compact=True)
            enc = processor.apply_chat_template(
                msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
            )
            enc.pop("token_type_ids", None)
            enc = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in enc.items()}
            for k, v in list(enc.items()):
                if torch.is_tensor(v) and v.is_floating_point():
                    enc[k] = v.to(torch.bfloat16)
            with torch.inference_mode():
                query, patches, shape, text_tokens = extract_prompt_features(
                    model, enc, image_id=image_id, merge_size=merge_size,
                    text_max_tokens=int(text_max_tokens),
                    use_prefix_cache=bool(use_prefix_cache),
                    image_key=str(data_dir_path / str(rec.get("prev_image") or "")) + "|" + str(rec["image"]),
                    prefix_state=prefix_state,
                    patch_layers=layers,
                )
            shard.append(
                {
                    "id": rec["id"],
                    "query": query[0].detach().to("cpu", dtype=torch.float16),
                    "patches": patches[0].detach().to("cpu", dtype=torch.float16),
                    "text": text_tokens[0].detach().to("cpu", dtype=torch.float16),
                    "patch_layers": list(layers),
                    "shape": list(shape),
                    "box": rec["_box_norm"],
                    "box_px": rec.get("bbox"),
                    "screen_size": rec["_screen"],
                    "image": rec.get("image"),
                    "prev_image": rec.get("prev_image"),
                    "platform": rec.get("platform"),
                    "instruction": rec.get("instruction") or rec.get("task"),
                }
            )
            del enc, query, patches, text_tokens
        tmp = shard_path.with_suffix(".tmp")
        torch.save(shard, tmp)
        os.replace(tmp, shard_path)
        written += 1
        done = min(total, start + len(shard))
        elapsed = time.time() - t0
        monitor.update(
            stage=f"extract:{split_name}", split=split_name, done=done, total=total,
            shards=written, elapsed_s=round(elapsed, 1),
            eta_min=round(elapsed / max(1, done) * (total - done) / 60.0, 1) if done else None,
            heartbeat_at=time.time(),
        )
        log(f"extract {split_name} {done}/{total} shards={written} elapsed={elapsed:.1f}s")


def _val_test_split(train_features: list[dict[str, Any]], val_fraction: float, seed: int):
    """Screenshot-grouped train/val split (deterministic)."""
    if val_fraction <= 0:
        return train_features, []
    by_image: dict[str, list[int]] = {}
    image_ids = {}
    for i, item in enumerate(train_features):
        image = str(item.get("image") or item["id"])
        # Preserve the historical split order for unique screenshots.
        group = image_ids.setdefault(item.get("_screen_hash") or image, image)
        by_image.setdefault(group, []).append(i)
    images = sorted(by_image)
    rng = random.Random(seed)
    rng.shuffle(images)
    n_val = max(1, int(round(len(images) * val_fraction))) if len(images) > 1 else 0
    val_images = set(images[:min(n_val, len(images) - 1)])
    val_idx = {i for image in val_images for i in by_image[image]}
    return ([item for i, item in enumerate(train_features) if i not in val_idx],
            [item for i, item in enumerate(train_features) if i in val_idx])


def _collate_batch(features: list[dict[str, Any]], batch: list[int], device: Any):
    """Collate cached feature records, padding instruction-token states if present."""
    q = torch.stack([features[i]["query"].to(device=device, dtype=torch.float32) for i in batch])
    p = torch.stack([features[i]["patches"].to(device=device, dtype=torch.float32) for i in batch])
    boxes = torch.tensor([features[i]["box"] for i in batch], dtype=torch.float32, device=device)
    text = None
    text_mask = None
    if all("text" in features[i] for i in batch):
        rows = [features[i]["text"].to(device=device, dtype=torch.float32) for i in batch]
        max_t = max(int(r.size(0)) for r in rows)
        hidden = int(rows[0].size(-1))
        text = torch.zeros((len(rows), max_t, hidden), dtype=torch.float32, device=device)
        text_mask = torch.zeros((len(rows), max_t), dtype=torch.bool, device=device)
        for b, row in enumerate(rows):
            t = int(row.size(0))
            text[b, :t] = row
            text_mask[b, :t] = True
    return q, p, boxes, text, text_mask


def _head_metrics(head: GroundingHead, features: list[dict[str, Any]], device: Any) -> dict[str, Any]:
    head.eval()
    hits = center_hits = strict_hits = predicted_center_hits = 0
    errs: list[float] = []
    cell_center_hits = 0
    oracle_offset_hits = 0
    samples: list[dict[str, Any]] = []
    groups: dict[tuple[int, int], list[int]] = {}
    for i, item in enumerate(features):
        groups.setdefault(tuple(item["shape"]), []).append(i)
    with torch.inference_mode():
        for shape, indices in groups.items():
            rows, cols = shape
            origin_cells = cells(rows, cols, device)
            scale = torch.tensor([cols, rows], device=device, dtype=torch.float32)
            for start in range(0, len(indices), 32):
                batch = indices[start:start + 32]
                q, p, boxes, text, text_mask = _collate_batch(features, batch, device)
                logits, offsets = head(q, p, shape, text=text, text_mask=text_mask)
                points = decode(logits, offsets, shape).cpu()
                predicted_centers = ((origin_cells[logits.argmax(-1)] + 0.5) / scale).cpu()
                target_center = torch.stack(
                    ((boxes[:, 0] + boxes[:, 2]) / 2.0, (boxes[:, 1] + boxes[:, 3]) / 2.0), dim=-1
                )
                scaled = target_center * scale
                yi = scaled[:, 1].floor().long().clamp(0, rows - 1)
                xi = scaled[:, 0].floor().long().clamp(0, cols - 1)
                cell_idx = yi * cols + xi
                cell_centers = (origin_cells[cell_idx] + 0.5) / scale
                local = (scaled - origin_cells[cell_idx]).clamp(0, 1)
                oracle_pts = (origin_cells[cell_idx] + local) / scale
                cell_centers, oracle_pts = cell_centers.cpu(), oracle_pts.cpu()
                for b, i in enumerate(batch):
                    item = features[i]
                    point = points[b]
                    eval_row = point_hit(point, item["box_px"], tuple(item["screen_size"]))
                    strict = point_hit(point, item["box_px"], tuple(item["screen_size"]), margin_px=0)
                    predicted = point_hit(predicted_centers[b], item["box_px"], tuple(item["screen_size"]))
                    strict_hits += int(strict["bbox_hit"])
                    predicted_center_hits += int(predicted["bbox_hit"])
                    hits += int(eval_row["bbox_hit"])
                    center_hits += int(eval_row["center_hit"])
                    errs.append(float(eval_row["center_err_px"]))
                    cell_row = point_hit(cell_centers[b], item["box_px"], tuple(item["screen_size"]))
                    cell_center_hits += int(cell_row["bbox_hit"])
                    oracle_row = point_hit(oracle_pts[b], item["box_px"], tuple(item["screen_size"]))
                    oracle_offset_hits += int(oracle_row["bbox_hit"])
                    samples.append(
                        {
                            "id": item["id"],
                            "platform": item.get("platform"),
                            "instruction": item.get("instruction"),
                            "box_px": item["box_px"],
                            "screen_size": item["screen_size"],
                            "shape": list(shape),
                            "pred": eval_row,
                            "top1_cell_center": predicted,
                            "oracle_cell_center": cell_row,
                        }
                    )
    n = max(1, len(features))
    return {
        "records": len(features),
        "bbox_hit": hits,
        "bbox_margin_px": 4.0,
        "strict_bbox_hit": strict_hits,
        "predicted_cell_center_bbox_hit": predicted_center_hits,
        "bbox_hit_rate": round(hits / n, 4),
        "center_hit": center_hits,
        "center_hit_rate": round(center_hits / n, 4),
        "mean_center_err_px": round(sum(errs) / n, 2) if errs else None,
        "median_center_err_px": round(statistics.median(errs), 2) if errs else None,
        "grid_center_oracle_bbox_hit": cell_center_hits,
        "grid_center_oracle_bbox_hit_rate": round(cell_center_hits / n, 4),
        "perfect_offset_same_cell_bbox_hit": oracle_offset_hits,
        "perfect_offset_same_cell_bbox_hit_rate": round(oracle_offset_hits / n, 4),
        "samples": samples,
    }


def _train_or_eval_inputs(args: argparse.Namespace, data_dir: Path) -> dict[str, list[dict[str, Any]]]:
    splits = {}
    if not args.eval_only:
        splits["train"] = (data_dir / args.train_file, args.max_train)
        if args.extra_train_jsonl:
            splits["extra"] = (Path(args.extra_train_jsonl), args.max_extra)
    if args.test_file and not args.train_only:
        splits["test"] = (Path(args.test_file), args.max_test)
    return {
        name: _prepare_records(load_jsonl(path)[:limit or None], name)
        for name, (path, limit) in splits.items()
    }


def _evaluate_checkpoint(ckpt: dict[str, Any], features: list[dict[str, Any]], device: Any) -> dict[str, Any]:
    head = make_head(
        ckpt.get("arch", "v1"), int(ckpt["hidden_size"]), latent=int(ckpt.get("latent", 128)),
        heads=int(ckpt.get("heads", 4)), dropout=float(ckpt.get("dropout", 0.0)),
        patch_hidden_size=ckpt.get("patch_hidden_size"),
    ).to(device)
    head.load_state_dict(ckpt["state_dict"])
    return _head_metrics(head, features, device)


def train_head(args: argparse.Namespace) -> int:
    if _IMPORT_ERROR is not None:
        print(f"training dependencies missing: {_IMPORT_ERROR}", file=sys.stderr)
        return 2
    data_dir = Path(args.data).resolve()
    cache_dir = Path(args.cache_dir)
    out_path = Path(args.output)
    results_path = Path(args.results)
    status_path = Path(args.monitor_status) if args.monitor_status else out_path.parent / "head_monitor_status.json"
    alerts_path = Path(args.monitor_alerts) if args.monitor_alerts else out_path.parent / "head_monitor_alerts.jsonl"
    paths = (out_path, results_path, status_path, alerts_path, status_path.with_suffix(".tmp"))
    if len({path.resolve() for path in paths}) != len(paths):
        raise ValueError("checkpoint, results, status, temporary status and alerts must use different files")
    ckpt = None
    if args.eval_only:
        if not args.test_file:
            raise ValueError("--eval-only requires --test-file and uses --output as its input checkpoint")
        ckpt = torch.load(out_path, map_location="cpu", weights_only=True)
        args.model = args.model or ckpt.get("model")
        if args.image_max_pixels is None:
            args.image_max_pixels = ckpt.get("image_max_pixels")
    args.model = args.model or "training/cache/Qwen2.5-Omni-3B"
    if args.image_max_pixels is None:
        args.image_max_pixels = 262144
    splits = _train_or_eval_inputs(args, data_dir)
    folders = _feature_dirs(args, splits, data_dir, cache_dir)
    missing = [name for name, rows in splits.items()
               if not all(p.is_file() for p in _shards(folders[name], len(rows)))]
    if args.skip_extract and missing:
        raise FileNotFoundError(f"no complete matching feature cache for {', '.join(missing)}. "
                                "Run without --skip-extract to extract matching features.")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    monitor = ProgressMonitor(status_path, alerts_path, interval=float(args.monitor_interval))
    monitor.start()
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(args.seed)
        random.seed(args.seed)
        if missing:
            from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration

            log(f"loading backbone {args.model} for extraction ...")
            processor = Qwen2_5OmniProcessor.from_pretrained(args.model)
            configure_image_pixels(processor, int(args.image_max_pixels))
            thinker = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
                args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa", low_cpu_mem_usage=True
            )
            needs_audio = any(r.get("audio") for name in missing for r in splits[name])
            model = prepare_grounding_backbone(thinker, include_audio=needs_audio).to(device)
            del thinker
            for name in missing:
                _split_features(
                    splits[name], data_dir, folders[name], model=model, processor=processor,
                    device=device, monitor=monitor, split_name=name,
                    text_max_tokens=int(args.text_max_tokens),
                    use_prefix_cache=not args.no_prefix_cache,
                    patch_layers=_parse_layers(args.extract_patch_layers),
                )
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if args.extract_only:
            monitor.update(stage="done", done_flag=True, done=True, heartbeat_at=time.time())
            log("extract-only complete")
            return 0
        if args.eval_only:
            # No training records, optimizer, checkpoint save, or architecture CLI defaults.
            test_features = _read_features(folders["test"], splits["test"])
            select = ckpt.get("patch_layers") or (
                _parse_layers(args.select_patch_layers) if args.select_patch_layers else None
            )
            test_features, _ = _apply_patch_selection(test_features, select)
            assert ckpt is not None
            metrics = _evaluate_checkpoint(ckpt, test_features, device)
            report = {
                "model": args.model, "image_max_pixels": args.image_max_pixels, "output": str(out_path),
                "arch": ckpt.get("arch", "v1"), "epoch": ckpt.get("epoch"), "test": metrics,
                "eval_only": True, "feature_key": folders["test"].name,
            }
            results_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            monitor.update(stage="done", done_flag=True, done=True, heartbeat_at=time.time())
            log(f"TEST bbox_hit={metrics['bbox_hit']}/{metrics['records']}")
            return 0
        train_features = _read_features(folders["train"], splits["train"])
        select_layers = _parse_layers(args.select_patch_layers) if args.select_patch_layers else None
        train_features, selected_layers = _apply_patch_selection(train_features, select_layers)
        train_features, val_features = _val_test_split(train_features, args.val_fraction, args.seed)
        extra_features = []
        if "extra" in splits:
            held_out = {r["_screen_hash"] for r in val_features}
            extra_features = [r for r in _read_features(folders["extra"], splits["extra"])
                              if r["_screen_hash"] not in held_out]
            extra_features, _ = _apply_patch_selection(extra_features, selected_layers)
            train_features.extend(extra_features)
        hidden_size = int(train_features[0]["query"].numel())
        patch_hidden_size = hidden_size * len(selected_layers)
        head = make_head(
            str(args.arch), hidden_size, latent=int(args.latent), heads=int(args.heads), dropout=float(args.dropout),
            patch_hidden_size=patch_hidden_size,
        ).to(device)
        log(f"train features={len(train_features)} val={len(val_features)} hidden={hidden_size} "
            f"patch_hidden={patch_hidden_size} patch_layers={selected_layers} latent={args.latent} device={device}")
        optimizer = torch.optim.AdamW(head.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(args.epochs)))
        best_state = None
        best_val = None
        history: list[dict[str, Any]] = []
        torch.manual_seed(args.seed)
        rng = random.Random(args.seed)
        for epoch in range(1, int(args.epochs) + 1):
            head.train()
            groups: dict[tuple[int, int], list[int]] = {}
            for idx, item in enumerate(train_features):
                groups.setdefault(tuple(item["shape"]), []).append(idx)
            batches: list[list[int]] = []
            for indices in groups.values():
                indices = list(indices)
                rng.shuffle(indices)
                for start in range(0, len(indices), int(args.batch_size)):
                    batches.append(indices[start : start + int(args.batch_size)])
            rng.shuffle(batches)
            optimizer.zero_grad(set_to_none=True)
            epoch_loss = 0.0
            steps = 0
            samples_seen = 0
            t0 = time.time()
            for pos, batch_indices in enumerate(batches):
                q, p, boxes, text, text_mask = _collate_batch(train_features, batch_indices, device)
                shape = tuple(train_features[batch_indices[0]]["shape"])
                logits, offsets = head(q, p, shape, text=text, text_mask=text_mask)
                loss = spatial_loss(logits, offsets, boxes, shape)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"non-finite loss at epoch {epoch} batch {pos}")
                # Group by image shape, but average over samples in the actual
                # accumulation window, including a short final window.
                start = (pos // args.grad_batches) * args.grad_batches
                group_size = sum(len(b) for b in batches[start:start + args.grad_batches])
                (loss * (len(batch_indices) / group_size)).backward()
                epoch_loss += float(loss.detach()) * len(batch_indices)
                samples_seen += len(batch_indices)
                steps += len(batch_indices)
                if (pos + 1) % max(1, int(args.grad_batches)) == 0 or pos + 1 == len(batches):
                    torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                if (pos + 1) % 50 == 0:
                    monitor.update(stage=f"train:epoch{epoch}", epoch=epoch, epochs=int(args.epochs), step=steps,
                                   train_steps=len(train_features), loss=round(epoch_loss / max(1, samples_seen), 5),
                                   done_flag=False, heartbeat_at=time.time())
            epoch_loss = epoch_loss / max(1, samples_seen)
            steps = samples_seen
            scheduler.step()
            row: dict[str, Any] = {
                "epoch": epoch,
                "loss": round(epoch_loss, 5),
                "lr": round(optimizer.param_groups[0]["lr"], 7),
                "elapsed_s": round(time.time() - t0, 1),
            }
            if val_features:
                val_metrics = _head_metrics(head, val_features, device)
                val_clean = {k: v for k, v in val_metrics.items() if k != "samples"}
                row["val"] = val_clean
                if best_val is None or (
                    val_clean["bbox_hit"], val_clean["center_hit"], -val_clean["mean_center_err_px"]
                ) > (
                    best_val["bbox_hit"], best_val["center_hit"], -best_val["mean_center_err_px"]
                ):
                    best_val = val_clean
                    best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
                    torch.save(
                        {
                            "state_dict": best_state,
                            "hidden_size": hidden_size,
                            "patch_hidden_size": int(patch_hidden_size),
                            "patch_layers": list(selected_layers),
                            "arch": str(args.arch),
                            "heads": int(args.heads),
                            "latent": int(args.latent),
                            "dropout": float(args.dropout),
                            "model": args.model,
                            "image_max_pixels": int(args.image_max_pixels),
                            "epoch": epoch,
                            "val": best_val,
                        },
                        out_path,
                    )
            else:
                best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
                torch.save(
                    {
                        "state_dict": best_state,
                        "hidden_size": hidden_size,
                        "patch_hidden_size": int(patch_hidden_size),
                        "patch_layers": list(selected_layers),
                        "arch": str(args.arch),
                        "heads": int(args.heads),
                        "latent": int(args.latent),
                        "dropout": float(args.dropout),
                        "model": args.model,
                        "image_max_pixels": int(args.image_max_pixels),
                        "epoch": epoch,
                        "val": None,
                    },
                    out_path,
                )
            history.append(row)
            monitor.update(stage=f"train:epoch{epoch}", epoch=epoch, epochs=int(args.epochs), step=steps,
                           train_steps=len(train_features), loss=row["loss"], val=row.get("val"), done_flag=False,
                           heartbeat_at=time.time())
            log(f"epoch {epoch}/{args.epochs} loss={row['loss']:.5f} lr={row['lr']:.2e} "
                f"val={row.get('val', {}).get('bbox_hit', '-') if val_features else '-'} elapsed={row['elapsed_s']}s")
        if best_state is not None:
            head.load_state_dict(best_state)
        results: dict[str, Any] = {
            "model": args.model,
            "image_max_pixels": int(args.image_max_pixels),
            "train_records": len(train_features),
            "extra_records": len(extra_features),
            "feature_keys": {name: path.name for name, path in folders.items()},
            "val_records": len(val_features),
            "hidden_size": hidden_size,
            "patch_hidden_size": int(patch_hidden_size),
            "patch_layers": list(selected_layers),
            "arch": str(args.arch),
            "heads": int(args.heads),
            "latent": int(args.latent),
            "epochs": int(args.epochs),
            "history": history,
            "best_val": best_val,
            "output": str(out_path),
        }
        if "test" in splits:
            test_features = _read_features(folders["test"], splits["test"])
            test_features, _ = _apply_patch_selection(test_features, selected_layers)
            monitor.update(stage="eval:test", done_flag=False, heartbeat_at=time.time())
            test_metrics = _head_metrics(head, test_features, device)
            results["test"] = test_metrics
            log(f"TEST bbox_hit={test_metrics['bbox_hit']}/{test_metrics['records']} "
                f"center_hit={test_metrics['center_hit']}/{test_metrics['records']} "
                f"mean_err={test_metrics['mean_center_err_px']} "
                f"grid_center_oracle={test_metrics['grid_center_oracle_bbox_hit']}/{test_metrics['records']}")
        results_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        monitor.update(stage="done", done_flag=True, done=True, heartbeat_at=time.time())
        log(f"saved head -> {out_path}; results -> {results_path}")
        return 0
    except Exception as exc:  # noqa: BLE001
        monitor.update(stage="error", error=repr(exc), done_flag=True, done=True, heartbeat_at=time.time())
        raise
    finally:
        monitor.stop()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", help="Backbone path (default: checkpoint model or training/cache/Qwen2.5-Omni-3B)")
    parser.add_argument("--data", required=True)
    parser.add_argument("--train-file", default="train.jsonl")
    parser.add_argument("--test-file", default="")
    parser.add_argument("--extra-train-jsonl", default="", help="Optional extra training JSONL with absolute image paths and bbox fields")
    parser.add_argument("--max-extra", type=int, default=0)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--output", default="grounding_head.pt", help="Training destination or --eval-only input checkpoint")
    parser.add_argument("--results", default="grounding_head_results.json")
    parser.add_argument("--image-max-pixels", type=int, help="Pixel budget (default: checkpoint value or 262144)")
    parser.add_argument("--arch", choices=["v1", "v2", "v3", "v4", "v5"], default="v1")
    parser.add_argument("--text-max-tokens", type=int, default=96, help="Post-image prompt token states stored per sample")
    parser.add_argument("--extract-patch-layers", default="-1", help="Comma-separated hidden-state indices to cache/concatenate")
    parser.add_argument("--select-patch-layers", default="", help="Comma-separated subset of cached layers for training")
    parser.add_argument("--no-prefix-cache", action="store_true", help="Disable visual prefix KV extraction optimization")
    parser.add_argument("--latent", type=int, default=128)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-batches", type=int, default=2, help="Number of mini-batches accumulated per optimizer step")
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--max-train", type=int, default=0)
    parser.add_argument("--max-test", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--monitor-status", default="")
    parser.add_argument("--monitor-alerts", default="")
    parser.add_argument("--monitor-interval", type=float, default=5.0)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--extract-only", action="store_true")
    mode.add_argument("--train-only", action="store_true", help="Skip test data and test evaluation")
    mode.add_argument("--eval-only", action="store_true", help="Read --output and evaluate --test-file without training")
    parser.add_argument("--skip-extract", action="store_true", help="Require a complete matching feature cache")
    args = parser.parse_args(argv)
    if args.extract_only and args.skip_extract:
        parser.error("--extract-only conflicts with --skip-extract")
    if args.eval_only and not args.test_file:
        parser.error("--eval-only requires --test-file")
    if min(args.max_train, args.max_extra, args.max_test) < 0:
        parser.error("record limits must be nonnegative")
    if not args.eval_only and (min(args.grad_batches, args.batch_size, args.epochs) < 1
                               or not 0 <= args.val_fraction < 1):
        parser.error("expected positive batches and epochs and a validation fraction in [0, 1)")
    if args.monitor_interval <= 0:
        parser.error("--monitor-interval must be positive")
    return train_head(args)


if __name__ == "__main__":
    raise SystemExit(main())
