"""Convert ServiceNow VideoCUA raw demonstrations into OpenSkydive trajectories.

VideoCUA (https://huggingface.co/datasets/ServiceNow/VideoCUA, MIT license) ships
87 per-application ZIPs. Each task folder has ``action_log.json`` plus a 30/60 fps
screen recording ``video/video.mp4``. This script samples the frame just before
each executable action, maps the action log to OpenSkydive actions, scales pixel
coordinates to the resized frame, adds ``prev_image`` temporal context and
optional 2-action chunks, and writes the standard JSONL schema so
``train_lora.py`` / ``evaluate_omni.py`` can use it directly.

Examples:
    # Fetch + convert a small subset (downloads raw_data/<app>.zip from the HF dataset)
    python training/import_videocua.py --fetch-apps "OnlyOffice Forms,GrassGIS,PDFedit,KDevelop" \
        --work-dir training/data/videocua_raw --out training/data/videocua_sample --chunks

    # Convert already-extracted app folders
    python training/import_videocua.py --raw-dir path/to/extracted --out training/data/videocua
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from openskydive.actions import normalize_action  # noqa: E402

DATASET_BASE = "https://huggingface.co/datasets/ServiceNow/VideoCUA/resolve/main/raw_data"
SKIP_ACTION_TYPES = {"MOVE_TO", "MOUSE_UP", "KEY_DOWN", "KEY_UP", "AFTER_LAST_ACTION", "WAIT"}
TERMINATE_TYPES = {"TERMINATE_SUCCESS", "TERMINATE", "DONE", "FINISH"}
KEY_ALIASES = {
    "return": "enter",
    "enter": "enter",
    "escape": "esc",
    "esc": "esc",
    "tab": "tab",
    "space": "space",
    "backspace": "backspace",
    "delete": "delete",
    "del": "delete",
    "home": "home",
    "end": "end",
    "page_up": "pageup",
    "pageup": "pageup",
    "page_down": "pagedown",
    "pagedown": "pagedown",
    "up": "up",
    "down": "down",
    "left": "left",
    "right": "right",
    "insert": "insert",
    "ctrl": "ctrl",
    "control": "ctrl",
    "shift": "shift",
    "alt": "alt",
    "option": "alt",
    "cmd": "cmd",
    "command": "cmd",
    "meta": "cmd",
    "win": "win",
    "super": "win",
    "period": "period",
    "comma": "comma",
    "slash": "slash",
    "minus": "minus",
    "equal": "equal",
    "plus": "plus",
    "grave": "backquote",
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def norm_key(token: str) -> str:
    t = str(token).strip()
    low = t.lower()
    if low in KEY_ALIASES:
        return KEY_ALIASES[low]
    if len(t) == 1:
        return low
    return low.replace(" ", "").replace("-", "")


def parse_hotkey(params: dict[str, Any]) -> str | None:
    keys = params.get("keys")
    if isinstance(keys, list) and keys:
        toks = [norm_key(k) for k in keys if str(k).strip()]
        return "+".join(toks) if toks else None
    raw = params.get("key") or params.get("text") or params.get("hotkey")
    if not raw:
        return None
    parts = [p for p in re.split(r"\s*\+\s*|\s+", str(raw).strip()) if p]
    toks = [norm_key(p) for p in parts]
    return "+".join(toks) if toks else None


def scale_coord(v: float, scale: float, limit: int) -> int:
    return max(0, min(limit - 1, int(round(float(v) * scale))))


def map_action_log(
    action_log: list[dict[str, Any]],
    orig_w: int,
    orig_h: int,
    *,
    target_width: int = 1280,
) -> tuple[list[dict[str, Any]], int, int]:
    """Map VideoCUA actions to OpenSkydive actions.

    Returns (events, out_w, out_h) where each event is
    ``{"timestamp": float, "action": dict, "description": str}``.
    """
    scale = min(1.0, target_width / float(orig_w)) if orig_w > 0 else 1.0
    out_w = max(1, int(round(orig_w * scale)))
    out_h = max(1, int(round(orig_h * scale)))
    cursor_x, cursor_y = out_w // 2, out_h // 2
    mouse_down_pos: tuple[int, int] | None = None
    events: list[dict[str, Any]] = []

    def pos_of(params: dict[str, Any]) -> tuple[int, int] | None:
        if params.get("x") is None or params.get("y") is None:
            return None
        try:
            return scale_coord(params["x"], scale, out_w), scale_coord(params["y"], scale, out_h)
        except (TypeError, ValueError):
            return None

    for item in action_log:
        if not isinstance(item, dict):
            continue
        atype = str(item.get("action_type") or "").upper()
        params = item.get("action_params") or {}
        ts = float(item.get("timestamp") or 0.0)
        if atype == "MOVE_TO":
            p = pos_of(params)
            if p is not None:
                cursor_x, cursor_y = p
            continue
        if atype == "MOUSE_DOWN":
            mouse_down_pos = (cursor_x, cursor_y)
            continue
        if atype == "MOUSE_UP":
            mouse_down_pos = None
            continue
        if atype in SKIP_ACTION_TYPES:
            continue
        if atype in TERMINATE_TYPES:
            events.append({"timestamp": ts, "action": {"type": "done", "text": "Task complete."}, "description": "done"})
            continue
        if atype == "CLICK":
            p = pos_of(params)
            if p is None:
                continue
            x, y = p
            cursor_x, cursor_y = x, y
            button = str(params.get("text") or params.get("button") or "left").strip().lower()
            try:
                clicks = int(params.get("numClicks") or params.get("click_count") or 1)
            except (TypeError, ValueError):
                clicks = 1
            if button.startswith("r"):
                action = {"type": "right_click", "x": x, "y": y, "label": "ui element"}
            elif clicks >= 2:
                action = {"type": "double_click", "x": x, "y": y, "label": "ui element"}
            else:
                action = {"type": "click", "x": x, "y": y, "label": "ui element"}
            events.append({"timestamp": ts, "action": action, "description": f"{action['type']} ({x}, {y})"})
            continue
        if atype == "DRAG_TO":
            p = pos_of(params)
            if p is None:
                continue
            sx, sy = mouse_down_pos if mouse_down_pos is not None else (cursor_x, cursor_y)
            ex, ey = p
            cursor_x, cursor_y = ex, ey
            mouse_down_pos = None
            if abs(ex - sx) < 2 and abs(ey - sy) < 2:
                continue
            action = {"type": "drag", "x": sx, "y": sy, "to_x": ex, "to_y": ey, "label": "ui element"}
            events.append({"timestamp": ts, "action": action, "description": f"drag ({sx}, {sy}) -> ({ex}, {ey})"})
            continue
        if atype == "SCROLL":
            raw = params.get("scrollY", params.get("scroll", params.get("dy", 0)))
            try:
                dy = float(raw)
            except (TypeError, ValueError):
                dy = 0.0
            if dy == 0:
                continue
            # pyautogui-style positive scroll means up; OpenSkydive positive amount = down.
            notches = int(round(abs(dy) / 120.0))
            amount = -max(1, notches) if dy > 0 else max(1, notches)
            action = {"type": "scroll", "x": cursor_x, "y": cursor_y, "amount": amount}
            events.append({"timestamp": ts, "action": action, "description": f"scroll {amount:+d}"})
            continue
        if atype in {"TYPE", "TYPING", "TEXT"}:
            text = params.get("text")
            if text is None or str(text) == "":
                continue
            action = {"type": "type", "text": str(text)}
            events.append({"timestamp": ts, "action": action, "description": f"type {str(text)[:40]!r}"})
            continue
        if atype == "PRESS":
            key = params.get("key") or params.get("text")
            if not key:
                continue
            combo = parse_hotkey({"key": key}) or norm_key(key)
            action = {"type": "key", "keys": combo}
            events.append({"timestamp": ts, "action": action, "description": f"key {combo}"})
            continue
        if atype == "HOTKEY":
            combo = parse_hotkey(params)
            if not combo:
                continue
            action = {"type": "key", "keys": combo}
            events.append({"timestamp": ts, "action": action, "description": f"key {combo}"})
            continue
        # Unknown action type: skip rather than emit an invalid training target.
    return events, out_w, out_h


def fetch_app_zip(app: str, zips_dir: Path) -> Path:
    """Download raw_data/<app>.zip from ServiceNow/VideoCUA into zips_dir."""
    zips_dir.mkdir(parents=True, exist_ok=True)
    dest = zips_dir / f"{app}.zip"
    if dest.exists() and dest.stat().st_size > 1000:
        return dest
    url = f"{DATASET_BASE}/{urllib.parse.quote(app + '.zip')}"
    log(f"download {url}")
    tmp = dest.with_suffix(".zip.part")
    req = urllib.request.Request(url, headers={"User-Agent": "openskydive-importer/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out, length=1024 * 1024)
    tmp.replace(dest)
    log(f"  -> {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
    return dest


def extract_zip(zip_path: Path, raw_dir: Path) -> Path:
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(raw_dir)
    return raw_dir


def _save_frame(cv2, frame, out_dir: Path, cache: dict[str, str], *, max_width: int) -> tuple[str, int, int] | None:
    if frame is None:
        return None
    h, w = frame.shape[:2]
    if w > max_width:
        scale = max_width / float(w)
        frame = cv2.resize(frame, (max_width, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    h2, w2 = frame.shape[:2]
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        return None
    data = buf.tobytes()
    digest = hashlib.sha1(data).hexdigest()[:16]
    rel = f"images/{digest}.jpg"
    if digest not in cache:
        (out_dir / rel).parent.mkdir(parents=True, exist_ok=True)
        (out_dir / rel).write_bytes(data)
        cache[digest] = rel
    return rel, w2, h2


def convert_task(
    cv2,
    task_dir: Path,
    out_dir: Path,
    frame_cache: dict[str, str],
    *,
    max_width: int = 1280,
    max_actions: int = 32,
    with_prev_frame: bool = True,
    with_chunks: bool = False,
    eval_ratio: float = 0.15,
) -> list[dict[str, Any]]:
    action_path = task_dir / "action_log.json"
    if not action_path.exists():
        return []
    data = json.loads(action_path.read_text(encoding="utf-8"))
    instruction = str(data.get("task_instruction") or "").strip()
    platform = str(data.get("platform") or task_dir.parent.name)
    action_log = data.get("action_log") or []
    if not instruction or not action_log:
        return []
    videos = sorted(p for p in (task_dir / "video").glob("*") if p.suffix.lower() in {".mp4", ".mov", ".avi", ".webm"})
    if not videos:
        return []
    video_path = videos[0]
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        log(f"warn: cannot open {video_path}")
        return []
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if width <= 0 or height <= 0:
            return []
        events, out_w, out_h = map_action_log(action_log, width, height, target_width=max_width)
        if len(events) > max_actions:
            # Keep the tail (where the task completes) plus evenly sampled earlier steps.
            head = events[: max_actions - 8]
            tail = events[-8:] if max_actions >= 8 else events[-max_actions:]
            events = head + [e for e in tail if e not in head]
        task_key = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"videocua_{platform}_{task_dir.name}")
        task_hash = int(hashlib.sha1(task_key.encode()).hexdigest()[:8], 16) % 100
        split = "eval" if task_hash < int(round(eval_ratio * 100)) else "train"
        task_text = f"On this {platform} app, please {instruction}"
        records: list[dict[str, Any]] = []
        history_lines: list[str] = []
        prev_rel: str | None = None
        for idx, ev in enumerate(events):
            ts = max(0.0, float(ev["timestamp"]) - 0.1)
            frame_num = int(round(ts * fps))
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
            ret, frame = cap.read()
            if not ret and frame_num > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame_num - 1))
                ret, frame = cap.read()
            saved = _save_frame(cv2, frame, out_dir, frame_cache, max_width=max_width) if ret else None
            if saved is None:
                continue
            rel, img_w, img_h = saved
            # map_action_log scaled coordinates for orig_w→target_width; if the real frame
            # size differs slightly from out_w/out_h, rescale action coordinates to match.
            action = dict(ev["action"])
            if img_w != out_w or img_h != out_h:
                fx, fy = img_w / float(out_w), img_h / float(out_h)
                for k, limit in (("x", img_w), ("to_x", img_w), ("y", img_h), ("to_y", img_h)):
                    if action.get(k) is not None:
                        action[k] = max(0, min(limit - 1, int(round(action[k] * (fx if k in {"x", "to_x"} else fy)))))
            try:
                normalize_action(action, img_w, img_h)
            except Exception:  # noqa: BLE001
                continue
            rec: dict[str, Any] = {
                "id": f"{task_key}-s{len(records) + 1}",
                "task_id": task_key,
                "split": split,
                "category": "videocua",
                "platform": platform,
                "lang": "en",
                "modality": "text",
                "task": task_text,
                "instruction": task_text,
                "image": rel,
                "audio": None,
                "history": list(history_lines[-8:]),
                "target_kind": "single",
                "target": {"thought": "", "message": "", "action": action},
                "step": len(records) + 1,
                "screen_size": [img_w, img_h],
            }
            if with_prev_frame and prev_rel:
                rec["prev_image"] = prev_rel
            records.append(rec)
            history_lines.append(ev["description"])
            prev_rel = rel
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
        return records
    finally:
        cap.release()


def convert_raw_dir(args: argparse.Namespace) -> int:
    try:
        import cv2  # type: ignore
    except Exception as exc:  # noqa: BLE001
        print("error: OpenCV (opencv-python-headless or opencv-python) is required to decode VideoCUA videos.", file=sys.stderr)
        print(f"details: {exc}", file=sys.stderr)
        return 2
    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    task_dirs = sorted(p.parent for p in raw_dir.rglob("action_log.json"))
    if args.platforms:
        wanted = {p.strip().lower() for p in args.platforms.split(",") if p.strip()}
        kept = []
        for td in task_dirs:
            try:
                d = json.loads((td / "action_log.json").read_text(encoding="utf-8"))
                if str(d.get("platform") or td.parent.name).lower() in wanted:
                    kept.append(td)
            except Exception:  # noqa: BLE001
                pass
        task_dirs = kept
    if args.max_tasks:
        task_dirs = task_dirs[: args.max_tasks]
    log(f"tasks to convert: {len(task_dirs)} from {raw_dir}")
    cache: dict[str, str] = {}
    all_records: list[dict[str, Any]] = []
    skipped = 0
    for i, td in enumerate(task_dirs):
        try:
            recs = convert_task(
                cv2,
                td,
                out_dir,
                cache,
                max_width=args.frame_width,
                max_actions=args.max_actions_per_task,
                with_prev_frame=not args.no_prev_frame,
                with_chunks=args.chunks,
                eval_ratio=args.eval_ratio,
            )
        except Exception as exc:  # noqa: BLE001
            log(f"  warn: {td}: {type(exc).__name__}: {exc}")
            recs = []
        if not recs:
            skipped += 1
        all_records.extend(recs)
        if (i + 1) % 10 == 0 or i + 1 == len(task_dirs):
            log(f"  converted {i + 1}/{len(task_dirs)} tasks · records={len(all_records)} · images={len(cache)}")
    if not all_records:
        print("error: no usable trajectory records were produced", file=sys.stderr)
        return 1
    # Ensure an eval split exists when there are enough tasks.
    has_eval = any(r["split"] == "eval" for r in all_records)
    has_train = any(r["split"] == "train" for r in all_records)
    if not has_eval or not has_train:
        task_ids = sorted({r["task_id"] for r in all_records})
        for tid in task_ids:
            split = "eval" if (int(hashlib.sha1(tid.encode()).hexdigest()[:8], 16) % 100) < max(1, int(round(args.eval_ratio * 100))) else "train"
            for r in all_records:
                if r["task_id"] == tid:
                    r["split"] = split
    train = [r for r in all_records if r["split"] == "train"]
    evals = [r for r in all_records if r["split"] == "eval"]
    (out_dir / "train.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train) + "\n", encoding="utf-8")
    (out_dir / "eval.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in evals) + ("\n" if evals else ""), encoding="utf-8")
    meta = {
        "name": "openskydive-videocua-sample",
        "source": "ServiceNow/VideoCUA (MIT)",
        "tasks_scanned": len(task_dirs),
        "tasks_skipped": skipped,
        "train_records": len(train),
        "eval_records": len(evals),
        "single_records": sum(1 for r in all_records if r.get("target_kind", "single") == "single"),
        "chunk_records": sum(1 for r in all_records if r.get("target_kind") == "chunk"),
        "unique_frames": len(cache),
        "features": {"prev_frame": not args.no_prev_frame, "action_chunks": bool(args.chunks)},
        "note": "Frames resized to max width; pixel coordinates rescaled to the resized frame. Hover MOVE_TO/KEY_DOWN/KEY_UP skipped.",
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(meta, indent=2, ensure_ascii=False))
    try:
        from check_dataset import check_dataset

        report, errors = check_dataset(out_dir)
        if errors:
            print(f"validation warnings/errors ({len(errors)}):")
            for e in errors[:10]:
                print(" -", e)
        else:
            print("✓ dataset valid (check_dataset)")
    except Exception as exc:  # noqa: BLE001
        log(f"check_dataset unavailable/skipped: {exc}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fetch-apps", default="", help="Comma-separated VideoCUA app archive names to download from HF (e.g. 'GrassGIS,PDFedit')")
    parser.add_argument("--work-dir", default="training/data/videocua_raw", help="Where downloaded ZIPs are extracted")
    parser.add_argument("--raw-dir", default="", help="Directory with extracted VideoCUA app folders (or zips)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--platforms", default="", help="Only convert tasks whose platform matches these comma-separated names")
    parser.add_argument("--frame-width", type=int, default=1280)
    parser.add_argument("--max-tasks", type=int, default=0)
    parser.add_argument("--max-actions-per-task", type=int, default=32)
    parser.add_argument("--eval-ratio", type=float, default=0.15)
    parser.add_argument("--no-prev-frame", action="store_true")
    parser.add_argument("--chunks", action="store_true")
    args = parser.parse_args()

    if args.fetch_apps:
        work = Path(args.work_dir)
        zips_dir = work / "zips"
        raw_dir = work / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        for app in [a.strip() for a in args.fetch_apps.split(",") if a.strip()]:
            zp = fetch_app_zip(app, zips_dir)
            extract_zip(zp, raw_dir)
        args.raw_dir = str(raw_dir)
    if not args.raw_dir:
        parser.error("either --raw-dir or --fetch-apps is required")
    return convert_raw_dir(args)


if __name__ == "__main__":
    raise SystemExit(main())
