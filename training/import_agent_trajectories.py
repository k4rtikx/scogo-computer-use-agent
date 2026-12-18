"""Import AgentNet and ProCUA-SFT desktop trajectory datasets into OpenSkydive format.

AgentNet (https://huggingface.co/datasets/xlangai/AgentNet, MIT, OpenCUA
arXiv:2508.09123): 22.6K human desktop tasks across Windows/macOS/Ubuntu, with
per-step screenshot + thought + natural-language action + PyAutoGUI code (code
uses normalized 0-1 coordinates, e.g. ``pyautogui.click(x=0.1632, y=0.2711)``).

ProCUA-SFT (https://huggingface.co/datasets/nvidia/ProCUA-SFT, CC BY 4.0,
arXiv:2606.17321): 93,566 synthetic desktop trajectories (~3.1M step-prefix
samples) distributed as tar.zst shards with ``trajectory.json`` + PNG
screenshots; each action record has ``screenshot`` and ``pyautogui_command``.

Both are converted to the standard train.jsonl / eval.jsonl schema:

    python training/import_agent_trajectories.py --format agentnet \
        --jsonl training/data/agentnet_raw/agentnet_win_mac_18k.jsonl \
        --image-dir training/data/agentnet_raw/win_mac_images \
        --out training/data/agentnet_sample --max-tasks 40 --chunks

    python training/import_agent_trajectories.py --format procua \
        --raw-dir training/data/procua_raw \
        --out training/data/procua_sample --max-tasks 40 --chunks

PyAutoGUI commands map to OpenSkydive actions: click/rightClick/doubleClick,
dragTo, scroll (sign inverted), write/typewrite, press, hotkey, sleep -> wait.
``--prev-frame`` adds temporal context and ``--chunks`` adds 2-action chunks.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path
from typing import Any, Iterator

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cua_import_utils import (  # noqa: E402
    attach_click_labels,
    clean_id,
    log,
    parse_pyautogui_commands,
    save_pil_jpeg,
    split_for,
    write_dataset,
)


def _iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                yield row


class _ImageResolver:
    """Resolve dataset image names against a directory (direct, then indexed)."""

    def __init__(self, image_dir: Path) -> None:
        self.image_dir = Path(image_dir)
        self._index: dict[str, Path] | None = None

    def resolve(self, name: str) -> Path | None:
        rel = str(name).replace("\\", "/").lstrip("/")
        for cand in (self.image_dir / rel, self.image_dir / "images" / rel, self.image_dir / Path(rel).name):
            if cand.exists():
                return cand
        if self._index is None:
            self._index = {}
            for p in self.image_dir.rglob("*"):
                if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
                    self._index.setdefault(p.name, p)
        return self._index.get(Path(rel).name)


def _convert_steps(
    steps: list[dict[str, Any]],
    *,
    source: str,
    platform: str,
    task_id_raw: str,
    task_text: str,
    out_dir: Path,
    img_cache: dict[str, str],
    max_width: int,
    max_actions: int,
    with_prev_frame: bool,
    with_chunks: bool,
    eval_ratio: float,
    coords: str,
    label_max_len: int = 80,
) -> tuple[list[dict[str, Any]], int]:
    task_id = f"{source}_{clean_id(task_id_raw)}"
    split = split_for(task_id, eval_ratio)
    records: list[dict[str, Any]] = []
    history: list[str] = []
    prev_rel: str | None = None
    missing_images = 0
    for step_idx, step in enumerate(steps):
        if max_actions and len(records) >= max_actions:
            break
        code = str(step.get("code") or "").strip()
        img_path = step.get("image")
        if not code or not isinstance(img_path, Path) or not img_path.exists():
            missing_images += 1
            continue
        try:
            with Image.open(img_path) as im:
                orig_w, orig_h = im.size
                saved = save_pil_jpeg(im, out_dir, img_cache, max_width=max_width)
        except Exception:  # noqa: BLE001
            missing_images += 1
            continue
        rel, out_w, out_h = saved
        actions = parse_pyautogui_commands(code, orig_w, orig_h, out_w, out_h, coords=coords)
        if not actions:
            continue
        desc = str(step.get("action") or "").strip()
        label = (desc or "ui element")[:label_max_len]
        actions = attach_click_labels(actions, label)
        thought = str(step.get("thought") or "")[:2000]
        message = str(step.get("message") or "")[:300]
        for action in actions:
            if max_actions and len(records) >= max_actions:
                break
            rec: dict[str, Any] = {
                "id": f"{task_id}-s{len(records) + 1}",
                "task_id": task_id,
                "split": split,
                "category": source,
                "platform": platform,
                "lang": "en",
                "modality": "text",
                "task": task_text,
                "instruction": task_text,
                "image": rel,
                "audio": None,
                "history": list(history[-8:]),
                "target_kind": "single",
                "target": {"thought": thought, "message": message, "action": action},
                "step": len(records) + 1,
                "screen_size": [out_w, out_h],
                "source": source,
            }
            if with_prev_frame and prev_rel:
                rec["prev_image"] = prev_rel
            records.append(rec)
            prev_rel = rel
        if desc:
            history.append(f"Step {step_idx + 1}: {desc[:200]}")
    if with_chunks and len(records) >= 2:
        chunks: list[dict[str, Any]] = []
        for i in range(len(records) - 1):
            base = dict(records[i])
            base["id"] = f"{records[i]['id']}-chunk2"
            base["target_kind"] = "chunk"
            base["chunk_len"] = 2
            base["target"] = {
                "thought": "",
                "message": "",
                "actions": [
                    (records[i]["target"] or {}).get("action") or {},
                    (records[i + 1]["target"] or {}).get("action") or {},
                ],
            }
            chunks.append(base)
        records.extend(chunks)
    return records, missing_images


def convert_agentnet(
    jsonl_path: Path,
    out_dir: Path,
    *,
    image_dir: Path | None = None,
    max_tasks: int = 0,
    max_actions_per_task: int = 32,
    max_width: int = 1280,
    eval_ratio: float = 0.15,
    with_prev_frame: bool = True,
    with_chunks: bool = False,
    min_alignment: int = 0,
    only_completed: bool = False,
    coords: str = "normalized",
) -> dict[str, Any]:
    jsonl_path = Path(jsonl_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    resolver = _ImageResolver(Path(image_dir) if image_dir else jsonl_path.parent)
    train: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    img_cache: dict[str, str] = {}
    tasks_processed = 0
    tasks_skipped = 0
    missing_images = 0
    rows_seen = 0
    action_types: collections.Counter = collections.Counter()
    for row in _iter_jsonl(jsonl_path):
        rows_seen += 1
        if max_tasks and tasks_processed >= max_tasks:
            break
        task_id = str(row.get("task_id") or f"row{rows_seen}")
        instruction = str(row.get("natural_language_task") or row.get("instruction") or row.get("actual_task") or "").strip()
        if not instruction:
            tasks_skipped += 1
            continue
        alignment = row.get("alignment_score")
        if min_alignment and isinstance(alignment, (int, float)) and alignment < min_alignment:
            tasks_skipped += 1
            continue
        if only_completed and not row.get("task_completed"):
            tasks_skipped += 1
            continue
        traj = row.get("traj") or []
        steps: list[dict[str, Any]] = []
        for item in traj:
            if not isinstance(item, dict):
                continue
            value = item.get("value") if isinstance(item.get("value"), dict) else {}
            if value.get("last_step_redundant") is True:
                continue
            img_name = item.get("image")
            if not isinstance(img_name, str) or not img_name:
                continue
            img_path = resolver.resolve(img_name)
            if img_path is None:
                missing_images += 1
                continue
            steps.append(
                {
                    "image": img_path,
                    "thought": value.get("thought") or value.get("observation") or "",
                    "message": "",
                    "action": value.get("action") or "",
                    "code": value.get("code") or "",
                }
            )
        if not steps:
            tasks_skipped += 1
            continue
        records, miss = _convert_steps(
            steps,
            source="agentnet",
            platform=str(row.get("platform") or row.get("os") or "agentnet"),
            task_id_raw=task_id,
            task_text=instruction,
            out_dir=out_dir,
            img_cache=img_cache,
            max_width=max_width,
            max_actions=max_actions_per_task,
            with_prev_frame=with_prev_frame,
            with_chunks=with_chunks,
            eval_ratio=eval_ratio,
            coords=coords,
        )
        missing_images += miss
        if not records:
            tasks_skipped += 1
            continue
        for rec in records:
            action_types[str((rec["target"] or {}).get("action", {}).get("type", "chunk" if "actions" in (rec["target"] or {}) else "?"))] += 1
            (train if rec["split"] == "train" else eval_rows).append(rec)
        tasks_processed += 1
        if tasks_processed % 10 == 0:
            log(f"agentnet: tasks={tasks_processed} train={len(train)} eval={len(eval_rows)}")

    meta = {
        "source": "xlangai/AgentNet",
        "license": "MIT",
        "citation": "OpenCUA: Open Foundations for Computer-Use Agents (arXiv:2508.09123)",
        "format": "openskydive_trajectory",
        "train": len(train),
        "eval": len(eval_rows),
        "tasks_processed": tasks_processed,
        "tasks_skipped": tasks_skipped,
        "rows_seen": rows_seen,
        "missing_images": missing_images,
        "action_types": dict(action_types),
        "config": {
            "jsonl": str(jsonl_path),
            "max_tasks": max_tasks,
            "max_actions_per_task": max_actions_per_task,
            "max_width": max_width,
            "eval_ratio": eval_ratio,
            "with_prev_frame": with_prev_frame,
            "with_chunks": with_chunks,
            "coords": coords,
        },
    }
    write_dataset(out_dir, train, eval_rows, meta)
    return meta


def _resolve_procua_image(raw_dir: Path, traj_path: Path, screenshot: str) -> Path | None:
    rel = str(screenshot).replace("\\", "/")
    candidates = [raw_dir / rel, traj_path.parent / rel, traj_path.parent / Path(rel).name]
    for c in candidates:
        if c.exists():
            return c
    return None


def convert_procua(
    raw_dir: Path,
    out_dir: Path,
    *,
    max_trajectories: int = 0,
    max_actions_per_task: int = 32,
    max_width: int = 1280,
    eval_ratio: float = 0.15,
    with_prev_frame: bool = True,
    with_chunks: bool = False,
    coords: str = "auto",
) -> dict[str, Any]:
    raw_dir = Path(raw_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    traj_files = sorted(raw_dir.rglob("trajectory.json"))
    train: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    img_cache: dict[str, str] = {}
    trajectories = 0
    skipped = 0
    missing_images = 0
    action_types: collections.Counter = collections.Counter()
    for traj_path in traj_files:
        if max_trajectories and trajectories >= max_trajectories:
            break
        try:
            data = json.loads(traj_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            skipped += 1
            continue
        goal = str(data.get("goal") or "").strip()
        if not goal:
            skipped += 1
            continue
        task_id = str(data.get("trajectory_id") or f"{traj_path.parent.parent.name}_{traj_path.parent.name}")
        metadata = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
        platform = str(metadata.get("os") or metadata.get("platform") or "procua")
        steps: list[dict[str, Any]] = []
        for step in data.get("steps") or []:
            if not isinstance(step, dict):
                continue
            subgoal = str(step.get("subgoal") or "").strip()
            for action in step.get("actions") or []:
                if not isinstance(action, dict):
                    continue
                screenshot = action.get("screenshot")
                if not isinstance(screenshot, str) or not screenshot:
                    continue
                img_path = _resolve_procua_image(raw_dir, traj_path, screenshot)
                if img_path is None:
                    missing_images += 1
                    continue
                ag = action.get("action_generation") if isinstance(action.get("action_generation"), dict) else {}
                code = str(action.get("pyautogui_command") or ag.get("code") or "").strip()
                thought = str(ag.get("thought") or action.get("raw_reasoning") or subgoal or "")[:2000]
                message = str(ag.get("action") or "")[:300]
                steps.append(
                    {
                        "image": img_path,
                        "thought": thought,
                        "message": message,
                        "action": subgoal or str(action.get("action_type") or "action"),
                        "code": code,
                    }
                )
        if not steps:
            skipped += 1
            continue
        records, miss = _convert_steps(
            steps,
            source="procua",
            platform=platform,
            task_id_raw=task_id,
            task_text=goal,
            out_dir=out_dir,
            img_cache=img_cache,
            max_width=max_width,
            max_actions=max_actions_per_task,
            with_prev_frame=with_prev_frame,
            with_chunks=with_chunks,
            eval_ratio=eval_ratio,
            coords=coords,
        )
        missing_images += miss
        if not records:
            skipped += 1
            continue
        for rec in records:
            target = rec["target"] or {}
            if isinstance(target.get("actions"), list):
                action_types["chunk"] += 1
            else:
                action_types[str((target.get("action") or {}).get("type", "?"))] += 1
            (train if rec["split"] == "train" else eval_rows).append(rec)
        trajectories += 1
        if trajectories % 10 == 0:
            log(f"procua: trajectories={trajectories} train={len(train)} eval={len(eval_rows)}")

    meta = {
        "source": "nvidia/ProCUA-SFT",
        "license": "CC BY 4.0",
        "citation": "ProCUA-SFT Technical Report (NVIDIA, arXiv:2606.17321)",
        "format": "openskydive_trajectory",
        "train": len(train),
        "eval": len(eval_rows),
        "trajectories_found": len(traj_files),
        "trajectories_processed": trajectories,
        "skipped": skipped,
        "missing_images": missing_images,
        "action_types": dict(action_types),
        "config": {
            "raw_dir": str(raw_dir),
            "max_trajectories": max_trajectories,
            "max_actions_per_task": max_actions_per_task,
            "max_width": max_width,
            "eval_ratio": eval_ratio,
            "with_prev_frame": with_prev_frame,
            "with_chunks": with_chunks,
            "coords": coords,
        },
    }
    write_dataset(out_dir, train, eval_rows, meta)
    return meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--format", choices=["agentnet", "procua"], required=True)
    parser.add_argument("--jsonl", default="", help="AgentNet JSONL path")
    parser.add_argument("--image-dir", default="", help="AgentNet extracted images directory")
    parser.add_argument("--raw-dir", default="", help="ProCUA extracted root (contains part_*/...)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-tasks", type=int, default=0, help="Max trajectories/tasks to process (0 = all)")
    parser.add_argument("--max-actions-per-task", type=int, default=32)
    parser.add_argument("--max-width", type=int, default=1280)
    parser.add_argument("--eval-ratio", type=float, default=0.15)
    parser.add_argument("--prev-frame", dest="prev_frame", action="store_true", default=True)
    parser.add_argument("--no-prev-frame", dest="prev_frame", action="store_false")
    parser.add_argument("--chunks", action="store_true")
    parser.add_argument("--min-alignment", type=int, default=0)
    parser.add_argument("--only-completed", action="store_true")
    parser.add_argument("--coords", choices=["auto", "normalized", "pixels"], default=None)
    args = parser.parse_args(argv)
    if args.format == "agentnet":
        if not args.jsonl:
            parser.error("--format agentnet requires --jsonl")
        coords = args.coords or "normalized"
        meta = convert_agentnet(
            Path(args.jsonl),
            Path(args.out),
            image_dir=Path(args.image_dir) if args.image_dir else None,
            max_tasks=args.max_tasks,
            max_actions_per_task=args.max_actions_per_task,
            max_width=args.max_width,
            eval_ratio=args.eval_ratio,
            with_prev_frame=args.prev_frame,
            with_chunks=args.chunks,
            min_alignment=args.min_alignment,
            only_completed=args.only_completed,
            coords=coords,
        )
        keys = ("train", "eval", "tasks_processed", "tasks_skipped", "missing_images", "action_types")
    else:
        if not args.raw_dir:
            parser.error("--format procua requires --raw-dir")
        coords = args.coords or "auto"
        meta = convert_procua(
            Path(args.raw_dir),
            Path(args.out),
            max_trajectories=args.max_tasks,
            max_actions_per_task=args.max_actions_per_task,
            max_width=args.max_width,
            eval_ratio=args.eval_ratio,
            with_prev_frame=args.prev_frame,
            with_chunks=args.chunks,
            coords=coords,
        )
        keys = ("train", "eval", "trajectories_processed", "skipped", "missing_images", "action_types")
    print(json.dumps({k: meta[k] for k in keys}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
