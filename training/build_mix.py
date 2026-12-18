"""Build a weighted, quality-filtered training mixture from OpenSkydive datasets.

This is the v3 data-curation entry point. It reads a recipe JSON describing
sources and target weights, applies quality gates (media existence,
screen-size/image agreement, coordinate bounds, click labels, action filtering,
deduplication, task-ID isolation and per-task caps), then selects records to
match the requested weights without duplicating samples. All media is copied
content-addressed into the output directory so the result is a self-contained
dataset compatible with ``train_lora.py`` and ``evaluate_omni.py``.

Example::

    python training/build_mix.py \
      --recipe training/mix_recipes/v3_l2_3b_pilot.json \
      --out training/data/mixed_v3_pilot

Recipe sources with relative ``dir`` resolve from the repository root. Missing
sources are reported and skipped; available sources are re-balanced up to their
capacity so a pilot can be built as data arrives.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import random
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAINING_DIR = Path(__file__).resolve().parent
for _path in (REPO_ROOT, TRAINING_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from check_dataset import check_dataset, file_digest, geometry_error, input_fingerprint  # noqa: E402
from openskydive.actions import ActionError, normalize_action  # noqa: E402

_MEDIA_FIELDS = ("image", "prev_image")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: expected a JSON object")
            rows.append(row)
    return rows


def _resolve_dir(raw: str, *, recipe_dir: Path | None = None) -> Path:
    p = Path(raw)
    if p.is_absolute():
        return p
    if recipe_dir is not None and (recipe_dir / p).exists():
        return (recipe_dir / p).resolve()
    return (REPO_ROOT / p).resolve()


def _action_list(target: Any) -> list[Any]:
    if not isinstance(target, dict):
        return []
    if isinstance(target.get("actions"), list):
        return list(target["actions"])
    if isinstance(target.get("action"), dict):
        return [target["action"]]
    return []


def _target_error(
    rec: dict[str, Any],
    *,
    width: int,
    height: int,
    require_click_label: bool,
    drop_actions: set[str],
) -> str | None:
    target = rec.get("target")
    actions = _action_list(target)
    if not actions:
        return "missing_target_actions"
    for raw in actions:
        if not isinstance(raw, dict):
            return "invalid_target_action"
        try:
            # Validate required fields/aliases without clamping coordinates.
            action = normalize_action(raw)
        except ActionError as exc:
            return f"invalid_action:{exc}"
        if action.type in drop_actions:
            return f"dropped_action:{action.type}"
        if require_click_label and action.type in {"click", "double_click", "right_click"}:
            if not (action.label or "").strip():
                return "missing_click_label"
        err = geometry_error(action, width, height)
        if err:
            return err
    return None


def _task_id(record: dict[str, Any]) -> str:
    return str(record.get("task_id") or record.get("id") or "")


def filter_records(
    records: list[dict[str, Any]],
    data_dir: Path,
    *,
    source_name: str,
    require_screen_matches_image: bool = True,
    require_click_label: bool = True,
    drop_actions: set[str] | None = None,
    max_per_task: int = 0,
    seed: int = 42,
    digest_cache: dict[Path, str] | None = None,
    observations: list[tuple[str, str]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Apply deterministic quality gates and return (kept, stats)."""
    drop = set(drop_actions) if drop_actions is not None else {"noop"}
    stats: collections.Counter = collections.Counter()
    seen_ids: set[str] = set()
    seen_records: set[str] = set()
    image_sizes: dict[str, tuple[int, int] | None] = {}
    digests = digest_cache if digest_cache is not None else {}
    kept: list[dict[str, Any]] = []

    for rec in records:
        rid = str(rec.get("id") or "")
        if not rid:
            stats["missing_id"] += 1
            continue
        if rid in seen_ids:
            stats["duplicate_id"] += 1
            continue
        seen_ids.add(rid)
        task = str(rec.get("task") or "").strip()
        if not task:
            stats["missing_task"] += 1
            continue
        if not isinstance(rec.get("history", []), list):
            stats["invalid_history"] += 1
            continue

        missing_media = False
        image_rel = str(rec.get("image") or "")
        img_path = data_dir / image_rel if image_rel else None
        if img_path is None or not img_path.is_file():
            stats["missing_image"] += 1
            continue
        if image_rel not in image_sizes:
            try:
                with Image.open(img_path) as im:
                    image_sizes[image_rel] = (im.width, im.height)
            except Exception:  # noqa: BLE001
                image_sizes[image_rel] = None
        img_size = image_sizes[image_rel]
        if img_size is None:
            stats["bad_image"] += 1
            continue

        for field in ("prev_image", "audio"):
            rel = rec.get(field)
            if rel and not (data_dir / str(rel)).is_file():
                missing_media = True
                stats[f"missing_{field}"] += 1
        if missing_media:
            continue

        raw_size = rec.get("screen_size")
        if isinstance(raw_size, (list, tuple)) and len(raw_size) >= 2:
            try:
                width, height = int(raw_size[0]), int(raw_size[1])
            except (TypeError, ValueError):
                stats["bad_screen_size"] += 1
                continue
            if width <= 0 or height <= 0:
                stats["bad_screen_size"] += 1
                continue
            if require_screen_matches_image and (width, height) != img_size:
                stats["screen_size_mismatch"] += 1
                continue
        else:
            width, height = img_size
        rec = dict(rec)
        rec["screen_size"] = [width, height]

        err = _target_error(
            rec,
            width=width,
            height=height,
            require_click_label=require_click_label,
            drop_actions=drop,
        )
        if err:
            stats[err.split(":", 1)[0]] += 1
            continue

        # Keep records with distinct previous frames, audio or prompt history.
        try:
            observation = input_fingerprint(rec, data_dir, digests)
        except OSError:
            stats["bad_image"] += 1
            continue
        if observations is not None:
            observations.append((_task_id(rec), observation))
        key = hashlib.sha1(
            json.dumps(
                [observation, rec.get("target")],
                sort_keys=True,
                ensure_ascii=False,
                default=str,
            ).encode("utf-8")
        ).hexdigest()
        if key in seen_records:
            stats["duplicate_record"] += 1
            continue
        seen_records.add(key)
        kept.append(rec)

    if max_per_task and max_per_task > 0:
        groups: dict[str, list[tuple[int, dict[str, Any]]]] = collections.defaultdict(list)
        for idx, rec in enumerate(kept):
            tid = _task_id(rec)
            groups[tid].append((idx, rec))
        selected_indices: set[int] = set()
        for tid in sorted(groups):
            items = groups[tid]
            if len(items) <= max_per_task:
                selected_indices.update(idx for idx, _ in items)
                continue
            # Keep evenly spaced steps to preserve temporal coverage.
            positions = [round(i * (len(items) - 1) / (max_per_task - 1)) for i in range(max_per_task)] if max_per_task > 1 else [0]
            for pos in sorted(set(positions)):
                selected_indices.add(items[pos][0])
            stats["capped_by_max_per_task"] += len(items) - len(set(positions))
        kept = [rec for idx, rec in enumerate(kept) if idx in selected_indices]

    stats["kept"] += len(kept)
    return kept, dict(stats)


def _allocate_counts(
    weights: dict[str, float],
    capacities: dict[str, int],
    total: int,
) -> dict[str, int]:
    """Allocate integer record counts by weight, capped by source capacity.

    Leftover budget from capped sources is redistributed proportionally among
    sources that still have capacity. Never duplicates a record.
    """
    counts = dict.fromkeys(weights, 0)
    active = {n: w for n, w in weights.items() if w > 0 and capacities.get(n, 0) > 0}
    left = min(int(total), sum(capacities[n] for n in active))
    while left > 0 and active:
        denominator = sum(active.values())
        shares = {n: left * (w / denominator) for n, w in active.items()}
        # Resolve capacity limits first. Rounding before redistribution can
        # overfill low-weight sources and even select explicitly disabled ones.
        capped = [n for n in active if shares[n] >= capacities[n]]
        if capped:
            for name in capped:
                counts[name] = capacities[name]
                left -= capacities[name]
                del active[name]
            continue
        for name, exact in shares.items():
            counts[name] = math.floor(exact)
            left -= counts[name]
        by_remainder = sorted(shares, key=lambda n: (counts[n] - shares[n], n))
        for name in by_remainder[:left]:
            counts[name] += 1
        break
    return counts


def _copy_media(src: Path, out: Path, subdir: str, cache: dict[Path, str], digests: dict[Path, str]) -> str:
    key = src.resolve()
    if key in cache:
        return cache[key]
    if not src.exists():
        return src.name
    digest = file_digest(src, digests)[:16]
    rel = f"{subdir}/{digest}{src.suffix.lower()}"
    dest = out / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        shutil.copy2(src, dest)
    cache[key] = rel
    return rel


def _prepare_records(
    records: list[dict[str, Any]],
    *,
    source_name: str,
    source_dir: Path,
    out: Path,
    cache: dict[Path, str],
    digests: dict[Path, str],
    split: str,
    selected_indices: list[int] | None = None,
) -> list[dict[str, Any]]:
    out_records: list[dict[str, Any]] = []
    iterable = records if selected_indices is None else [records[i] for i in selected_indices]
    for rec in iterable:
        r = dict(rec)
        original_task_id = _task_id(r)
        original_id = str(r.get("id") or original_task_id)
        r["source_dataset"] = source_name
        r["source_task_id"] = original_task_id
        r["source_id"] = original_id
        r["task_id"] = f"{source_name}:{original_task_id}"
        r["id"] = f"{source_name}:{original_id}"
        for field in _MEDIA_FIELDS:
            if r.get(field):
                r[field] = _copy_media(source_dir / str(r[field]), out, "images", cache, digests)
        if r.get("audio"):
            r["audio"] = _copy_media(source_dir / str(r["audio"]), out, "audio", cache, digests)
        r["split"] = split
        out_records.append(r)
    return out_records


def _check_previous_mix(out: Path) -> None:
    """Allow clean rebuilds only over an empty directory or an earlier mix."""
    if not out.exists():
        return
    if not out.is_dir():
        raise ValueError(f"output is not a directory: {out}")
    entries = {p.name for p in out.iterdir()}
    if not entries:
        return
    manifests = {"train.jsonl", "eval.jsonl", "meta.json"}
    if not manifests <= entries or entries - manifests - {"images", "audio"}:
        raise ValueError(f"output contains unrelated files: {out}")
    for name in entries:
        path = out / name
        if path.is_symlink() or path.resolve() != path:
            raise ValueError(f"output contains a linked path: {path}")
    try:
        meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
        if not isinstance(meta, dict) or not {"sources", "quality_gates", "train_records"} <= meta.keys():
            raise ValueError("missing mix metadata")
        media = set()
        for split in ("train", "eval"):
            with (out / f"{split}.jsonl").open(encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        row = json.loads(line)
                        media.update(row[k] for k in ("image", "prev_image", "audio") if row.get(k))
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        raise ValueError(f"output is not a recognized mix: {out}") from exc
    for name in entries & {"images", "audio"}:
        for file in (out / name).iterdir():
            if file.is_symlink() or not file.is_file() or f"{name}/{file.name}" not in media:
                raise ValueError(f"output contains unrelated files: {file}")


def build_mix(
    recipe: dict[str, Any],
    out: Path,
    *,
    recipe_dir: Path | None = None,
    total_train: int | None = None,
    seed: int | None = None,
    clean: bool = True,
) -> dict[str, Any]:
    """Validate a new mix before replacing any existing generated dataset."""
    out = Path(out)
    if out.is_symlink() or out.resolve() != out.parent.resolve() / out.name:
        raise ValueError(f"output must be a dedicated directory, not a link: {out}")
    out = out.resolve()
    sources = recipe.get("sources")
    if not isinstance(sources, list) or not sources:
        raise ValueError("recipe.sources must be a non-empty list")
    for spec in sources:
        if not isinstance(spec, dict) or not spec.get("dir"):
            raise ValueError("each source needs a dataset directory")
        source = _resolve_dir(str(spec["dir"]), recipe_dir=recipe_dir).resolve()
        if out == source or out in source.parents:
            raise ValueError(f"output would replace a source directory: {source}")
    if not clean:
        return _write_mix(recipe, out, recipe_dir, total_train, seed)
    _check_previous_mix(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix=".openskydive-mix-", dir=out.parent))
    staged, previous = scratch / "new", scratch / "previous"
    published = False
    try:
        meta = _write_mix(recipe, staged, recipe_dir, total_train, seed)
        if out.exists():
            _check_previous_mix(out)
            out.rename(previous)
        try:
            staged.rename(out)
            published = True
        except BaseException:
            if previous.exists():
                previous.rename(out)
            raise
        return meta
    finally:
        # Preserve the backup if even restoring the previous name failed.
        if published or not previous.exists():
            shutil.rmtree(scratch)


def _write_mix(
    recipe: dict[str, Any], out: Path, recipe_dir: Path | None, total_train: int | None, seed: int | None,
) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    recipe_seed = int(seed if seed is not None else recipe.get("seed", 42))
    recipe_defaults = {
        "require_screen_matches_image": bool(recipe.get("require_screen_matches_image", True)),
        "require_click_label": bool(recipe.get("require_click_label", True)),
        "max_per_task": int(recipe.get("max_per_task", 20) or 0),
        "drop_actions": set(recipe.get("drop_actions", ["noop"]) or []),
    }
    requested_total = int(total_train if total_train is not None else recipe.get("total_train", 0) or 0)
    sources = recipe["sources"]

    prepared: dict[str, dict[str, Any]] = {}
    weights: dict[str, float] = {}
    capacities: dict[str, int] = {}
    digest_cache: dict[Path, str] = {}
    eval_inputs: set[str] = set()

    for spec in sources:
        name = str(spec.get("name") or "").strip()
        if not name:
            raise ValueError(f"source missing name: {spec!r}")
        if name in prepared:
            raise ValueError(f"duplicate source name: {name}")
        weight = float(spec.get("weight", 1.0))
        if not math.isfinite(weight) or weight < 0:
            raise ValueError(f"weight must be finite and non-negative for {name}")
        source_dir = _resolve_dir(str(spec.get("dir") or ""), recipe_dir=recipe_dir).resolve()
        train_path = source_dir / "train.jsonl"
        if not train_path.exists() and (source_dir / "distilled.jsonl").exists():
            # distill_teacher.py writes distilled.jsonl; accept it directly as a source.
            train_path = source_dir / "distilled.jsonl"
        eval_path = source_dir / "eval.jsonl"
        if not source_dir.exists() or not train_path.exists():
            prepared[name] = {
                "name": name,
                "dir": str(source_dir),
                "missing": True,
                "available": 0,
                "filtered": {},
                "selected": 0,
                "weight": weight,
            }
            weights[name] = weight
            capacities[name] = 0
            continue

        train_raw = load_jsonl(train_path)
        max_per_task = int(spec.get("max_per_task", recipe_defaults["max_per_task"]) or 0)
        drop_actions = set(spec.get("drop_actions", recipe_defaults["drop_actions"]) or [])
        filters = {
            "source_name": name,
            "require_screen_matches_image": bool(spec.get("require_screen_matches_image", recipe_defaults["require_screen_matches_image"])),
            "require_click_label": bool(spec.get("require_click_label", recipe_defaults["require_click_label"])),
            "drop_actions": drop_actions,
            "max_per_task": max_per_task,
            "seed": recipe_seed,
            "digest_cache": digest_cache,
        }
        train_observations: list[tuple[str, str]] = []
        train_filtered, train_stats = filter_records(train_raw, source_dir, observations=train_observations, **filters)

        eval_filtered: list[dict[str, Any]] = []
        eval_stats: dict[str, Any] = {}
        eval_task_ids: set[str] = set()
        if eval_path.exists():
            eval_raw = load_jsonl(eval_path)
            eval_task_ids = {_task_id(row) for row in eval_raw}
            eval_observations: list[tuple[str, str]] = []
            eval_filtered, eval_stats = filter_records(eval_raw, source_dir, observations=eval_observations, **filters)
            eval_inputs.update(key for _, key in eval_observations)
            eval_cap = int(spec.get("eval_max_records", recipe.get("eval_max_records", 0)) or 0)
            if eval_cap > 0:
                eval_filtered = eval_filtered[:eval_cap]

        prepared[name] = {
            "name": name,
            "dir": str(source_dir),
            "missing": False,
            "max_records": int(spec.get("max_records", 0) or 0),
            "train_observations": train_observations,
            "eval_task_ids": eval_task_ids,
            "raw_train": len(train_raw),
            "filtered": train_stats,
            "eval_available": len(eval_filtered),
            "eval_filtered": eval_stats,
            "train_records": train_filtered,
            "eval_records": eval_filtered,
            "selected": 0,
            "eval_selected": 0,
            "weight": weight,
            "max_per_task": max_per_task,
        }
        weights[name] = weight

    available_names = [name for name, item in prepared.items() if not item["missing"]]
    if not available_names:
        raise ValueError("no available sources found for recipe; check dataset directories")

    # Reserve complete trajectories before shuffling or filling source quotas.
    # Task IDs are source-local, but identical inputs can cross dataset names.
    for name in available_names:
        item = prepared[name]
        held_out = item.pop("eval_task_ids")
        held_out.update(tid for tid, key in item.pop("train_observations") if key in eval_inputs)
        rows = item["train_records"]
        eligible = [row for row in rows if _task_id(row) not in held_out]
        item["filtered"]["excluded_eval_overlap"] = len(rows) - len(eligible)
        item["filtered"]["kept"] = len(eligible)
        random.Random(f"{recipe_seed}:{name}").shuffle(eligible)
        if item["max_records"] > 0:
            eligible = eligible[:item["max_records"]]
        item["train_records"] = eligible
        item["available"] = capacities[name] = len(eligible)

    eligible_total = sum(capacities[name] for name in available_names if weights[name] > 0)
    effective_total = requested_total if requested_total > 0 else eligible_total
    counts = _allocate_counts({n: weights.get(n, 0.0) for n in available_names}, capacities, effective_total)
    if not sum(counts.values()):
        raise ValueError("no usable training records after filtering and allocation")

    # Build train split and size-balanced eval split.
    train_records: list[dict[str, Any]] = []
    eval_records: list[dict[str, Any]] = []
    media_cache: dict[Path, str] = {}
    for name in available_names:
        item = prepared[name]
        n = counts.get(name, 0)
        idxs = list(range(min(n, len(item["train_records"]))))
        item["selected"] = len(idxs)
        item["achieved_weight"] = round(item["selected"] / max(1, sum(counts.values())), 4)
        train_records.extend(
            _prepare_records(
                item["train_records"],
                source_name=name,
                source_dir=Path(item["dir"]),
                out=out,
                cache=media_cache,
                digests=digest_cache,
                split="train",
                selected_indices=idxs,
            )
        )
        # Include all filtered source eval records (respecting the recipe's
        # eval split contract and no train/eval task leakage).
        eval_idxs = list(range(len(item["eval_records"])))
        item["eval_selected"] = len(eval_idxs)
        eval_records.extend(
            _prepare_records(
                item["eval_records"],
                source_name=name,
                source_dir=Path(item["dir"]),
                out=out,
                cache=media_cache,
                digests=digest_cache,
                split="eval",
                selected_indices=eval_idxs,
            )
        )

    # Shuffle training order deterministically while preserving within-record fields.
    rng = random.Random(recipe_seed)
    rng.shuffle(train_records)

    (out / "train.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train_records) + ("\n" if train_records else ""),
        encoding="utf-8",
    )
    (out / "eval.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in eval_records) + ("\n" if eval_records else ""),
        encoding="utf-8",
    )

    def _source_report(name: str) -> dict[str, Any]:
        item = prepared[name]
        rep = {
            "name": name,
            "dir": item["dir"],
            "missing": item.get("missing", False),
            "weight": item.get("weight"),
            "selected": item.get("selected", 0),
            "eval_selected": item.get("eval_selected", 0),
            "available": item.get("available", 0),
            "raw_train": item.get("raw_train", 0),
            "filtered": item.get("filtered", {}),
            "eval_available": item.get("eval_available", 0),
            "eval_filtered": item.get("eval_filtered", {}),
        }
        if not item.get("missing"):
            rep["achieved_ratio"] = round(item["selected"] / max(1, len(train_records)), 4)
        return rep

    meta = {
        "name": recipe.get("name", "openskydive-mixed"),
        "description": recipe.get("description", ""),
        "recipe": recipe.get("name"),
        "seed": recipe_seed,
        "requested_train": requested_total,
        "target_train": effective_total,
        "train_records": len(train_records),
        "shortfall": max(0, effective_total - len(train_records)),
        "eval_records": len(eval_records),
        "source_train_records": sum(item.get("available", 0) for item in prepared.values() if not item.get("missing")),
        "source_eval_records": sum(item.get("eval_available", 0) for item in prepared.values() if not item.get("missing")),
        "chunk_records": sum(1 for r in train_records if r.get("target_kind") == "chunk"),
        "prev_frame_records": sum(1 for r in train_records if r.get("prev_image")),
        "audio_records": sum(1 for r in train_records if r.get("audio")),
        "unique_task_ids": len({r["task_id"] for r in train_records}),
        "image_files": len(list((out / "images").glob("*"))) if (out / "images").exists() else 0,
        "audio_files": len(list((out / "audio").glob("*"))) if (out / "audio").exists() else 0,
        "sources": [_source_report(name) for name in prepared],
        "quality_gates": {
            "require_screen_matches_image": recipe_defaults["require_screen_matches_image"],
            "require_click_label": recipe_defaults["require_click_label"],
            "max_per_task": recipe_defaults["max_per_task"],
            "drop_actions": sorted(recipe_defaults["drop_actions"]),
        },
        "timestamp": time.time(),
    }
    # Per-source overrides were applied during filtering. Check common gates
    # again on the copied files before publishing the new manifests.
    gates = {
        key: all(spec.get(key, recipe_defaults[key]) for spec in sources)
        for key in ("require_click_label", "require_screen_matches_image")
    }
    report, errors = check_dataset(out, strict_splits=True, **gates)
    if errors:
        raise ValueError(f"mixed dataset failed validation ({len(errors)} errors): " + " | ".join(errors[:5]))
    meta["input_overlap"] = report["input_overlap"]
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recipe", required=True, help="Path to mix recipe JSON")
    parser.add_argument("--out", required=True, help="Output dataset directory")
    parser.add_argument("--total-train", type=int, default=None, help="Override recipe total_train")
    parser.add_argument("--seed", type=int, default=None, help="Override recipe seed")
    args = parser.parse_args(argv)
    recipe_path = Path(args.recipe)
    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    out = Path(args.out)
    meta = build_mix(
        recipe,
        out,
        recipe_dir=recipe_path.parent,
        total_train=args.total_train,
        seed=args.seed,
    )
    print(json.dumps(meta, indent=2, ensure_ascii=False))
    if meta["shortfall"]:
        print(f"Warning: only {meta['train_records']} of {meta['target_train']} requested training records available", file=sys.stderr)
    print("✓ mixed dataset valid (check_dataset)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
