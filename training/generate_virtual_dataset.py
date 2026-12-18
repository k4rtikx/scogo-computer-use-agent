"""Generate an expert trajectory SFT dataset on the virtual OpenSkydive desktop.

Each record contains:
  task / instruction, the frame *before* the action (deduplicated JPEG),
  optional synthesized spoken instruction (WAV via Windows SAPI), recent
  history, and the expert's JSON action target from the scripted planner.

Run from the repository root:

    python training/generate_virtual_dataset.py --out training/data/virtual

The script also synthesizes a spoken variant of selected tasks (English/Zira and
Chinese/Huihui) so an omni model (e.g. Qwen2.5-Omni) can be trained on
screen-frame + audio-instruction -> action trajectories.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from openskydive.backends.virtual import VirtualRuntime  # noqa: E402
from openskydive.providers.base import PlanContext  # noqa: E402
from openskydive.providers.mock import MockProvider  # noqa: E402

EN_NOTES = [
    "Skydive streams live screen video and voice into the model.",
    "The launch checklist is ready for review.",
    "Buy milk and call the design team on Friday.",
    "OpenSkydive runs real-time computer-use tasks locally.",
    "Draft the release notes for version zero point one.",
    "Remember to review the safety monitor thresholds.",
    "The quick brown fox jumps over the lazy dog.",
    "Ship the weekly update before noon tomorrow.",
    "Test the annotation overlay on the photo app.",
    "Meet the team at nine thirty in the morning.",
    "Keep the demo short and focused on speed.",
    "Check the token usage after the benchmark run.",
    "Write down three ideas for the onboarding flow.",
    "The new sidebar layout looks clean and fast.",
    "Follow up with the customer about the invoice.",
    "Schedule a follow-up call next Tuesday.",
]
ZH_NOTES = [
    "Skydive 通过实时屏幕视频和语音理解桌面操作。",
    "今天的发布清单已经准备好了。",
    "周五之前完成设计评审和产品演示。",
    "OpenSkydive 可以在本地实时控制电脑。",
    "记得检查安全确认弹窗和审计日志。",
    "下周二上午十点开会讨论新版本。",
    "把用户反馈整理成三条改进建议。",
    "实时响应和随时打断是最重要的体验。",
]
EN_MESSAGES = [
    "The launch checklist is ready",
    "Running the final checks now",
    "Can we move the review to 3 pm?",
    "The demo went great — thanks everyone!",
    "Please send me the latest roadmap.",
    "I pushed the fix for the overlay bug.",
    "See you at the standup tomorrow morning.",
    "The benchmark finished with five out of five.",
    "Let's ship the beta on Friday afternoon.",
    "The new onboarding video is uploaded.",
    "Thanks for the quick review!",
    "I will share the audit log after the call.",
]
ZH_MESSAGES = [
    "发布清单已经准备好了",
    "我正在做最后的检查",
    "会议改到下午三点可以吗",
    "演示很顺利，谢谢大家",
    "请把最新的路线图发给我",
    "我已经推送了标注界面的修复",
    "明天早上站会见",
    "基准测试全部通过了",
]
EN_FILES = ["roadmap.md", "expenses.csv", "photo.png", "notes.txt"]
TASKS_SPEC = [
    # (category, template, payload, lang)
    ("notes", "Write a note: {x}", EN_NOTES, "en"),
    ("notes", "Take a note: {x}", EN_NOTES, "en"),
    ("notes", "Create a note that says: {x}", EN_NOTES, "en"),
    ("notes", "Save this in Notes: {x}", EN_NOTES, "en"),
    ("notes", "在笔记里写下：{x}", ZH_NOTES, "zh"),
    ("notes", "帮我记一条笔记：{x}", ZH_NOTES, "zh"),
    ("message", "Send a message: {x}", EN_MESSAGES, "en"),
    ("message", "Message Skydive Team: {x}", EN_MESSAGES, "en"),
    ("message", "Send a message to Skydive Team: {x}", EN_MESSAGES, "en"),
    ("message", "给 Skydive Team 发消息：{x}", ZH_MESSAGES, "zh"),
    ("message", "发送消息：{x}", ZH_MESSAGES, "zh"),
    ("delete", "Delete {x}", EN_FILES, "en"),
    ("delete", "Remove {x} permanently", EN_FILES, "en"),
    ("delete", "删除 {x}", EN_FILES, "zh"),
    ("annotate", "Annotate the photo", ["photo"], "en"),
    ("annotate", "Circle the sun in the photo", ["photo"], "en"),
    ("annotate", "在照片上圈出太阳", ["photo"], "zh"),
]


def build_tasks(*, allow_eval_overlap: bool = False) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    counters: dict[str, int] = {}
    for category, template, pool, lang in TASKS_SPEC:
        n = counters.get(template, 0)
        counters[template] = n + 1
        count = 3 if category != "delete" else 2
        for i in range(count):
            payload = pool[(n * 3 + i * 2 + len(tasks)) % len(pool)]
            tasks.append(
                {
                    "task": template.format(x=payload),
                    "category": category,
                    "lang": lang,
                    "modality": "audio" if (len(tasks) % 3 == 0) else "text",
                    "payload": payload,
                }
            )
    # Deterministic split: every 4th task in each category is held out for eval.
    seen: dict[str, int] = {}
    for t in tasks:
        i = seen.get(t["category"], 0)
        seen[t["category"]] = i + 1
        t["split"] = "eval" if i % 4 == 1 else "train"
    for i, t in enumerate(tasks):
        t["task_id"] = f"t{i:03d}"
    if not allow_eval_overlap:
        # The annotation templates have one payload repeated across modalities.
        # Keep the original evaluation tasks and IDs, even when TTS is absent.
        held_out = {t["task"] for t in tasks if t["split"] == "eval"}
        tasks = [t for t in tasks if t["split"] == "eval" or t["task"] not in held_out]
    return tasks


async def collect_trajectory(
    task: dict[str, Any],
    out_dir: Path,
    images_dir: Path,
    frames_index: dict[str, str],
    *,
    with_prev_frame: bool = False,
    with_chunks: bool = False,
) -> list[dict[str, Any]]:
    runtime = VirtualRuntime()
    provider = MockProvider()
    history: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    prev_frame_rel: str | None = None
    step = 0
    while step < 12:
        frame = await runtime.capture()
        meta = runtime.metadata()
        meta = dict(meta)
        meta["virtual_state"] = {k: v for k, v in meta.items() if k not in {"targets", "mode"}}
        ctx = PlanContext(
            task=task["task"],
            step=step + 1,
            screen=frame,
            screen_size=runtime.size,
            history=list(history),
            metadata=meta,
        )
        plan = await provider.plan(ctx)
        # Save unique frame.
        from io import BytesIO

        buf = BytesIO()
        frame.save(buf, format="JPEG", quality=88)
        jpeg = buf.getvalue()
        digest = hashlib.sha1(jpeg).hexdigest()[:16]
        if digest not in frames_index:
            rel = f"images/{digest}.jpg"
            (out_dir / rel).parent.mkdir(parents=True, exist_ok=True)
            (out_dir / rel).write_bytes(jpeg)
            frames_index[digest] = rel
        current_rel = frames_index[digest]
        history_lines = []
        for h in history[-8:]:
            a = h.get("action") or {}
            if h.get("kind") == "denied":
                history_lines.append(f"previous step denied: {h.get('detail', '')}")
            else:
                history_lines.append(f"{a.get('type')} {a.get('label') or a.get('text') or ''} -> {'ok' if h.get('ok') else 'failed'}: {h.get('detail', '')}".strip())
        record: dict[str, Any] = {
            "id": f"{task['task_id']}-s{step + 1}",
            "task_id": task["task_id"],
            "split": task["split"],
            "category": task["category"],
            "lang": task["lang"],
            "modality": task["modality"],
            "task": task["task"],
            "instruction": task["task"],
            "image": current_rel,
            "audio": None,  # filled in later if this is an audio task
            "history": history_lines,
            "target_kind": "single",
            "target": plan.to_dict(),
            "step": step + 1,
            "screen_size": list(runtime.size),
        }
        if with_prev_frame:
            record["prev_image"] = prev_frame_rel
        records.append(record)
        action = plan.action
        if action.type == "done":
            break
        result = await runtime.execute(action, cursor_speed=0, annotate_ttl_ms=6000)
        history.append(
            {
                "step": step + 1,
                "action": action.to_dict(),
                "describe": action.describe(),
                "ok": result.ok,
                "detail": result.detail,
            }
        )
        prev_frame_rel = current_rel
        step += 1

    if with_chunks:
        actions = [r["target"].get("action") or {} for r in records]
        chunk_records: list[dict[str, Any]] = []
        for i in range(len(actions) - 1):
            # Action chunking (VLA style): predict the next two consecutive actions
            # from the same observation, mirroring Skydive's batched command stream.
            base = dict(records[i])
            base["id"] = f"{records[i]['id']}-chunk2"
            base["target_kind"] = "chunk"
            base["chunk_len"] = 2
            base["target"] = {
                "thought": (records[i]["target"] or {}).get("thought", ""),
                "message": "",
                "actions": [actions[i], actions[i + 1]],
            }
            chunk_records.append(base)
        records.extend(chunk_records)
    return records


def synthesize_speech(jobs: list[dict[str, str]]) -> bool:
    """Batch-synthesize WAV files with Windows SAPI (System.Speech)."""
    if not jobs:
        return True
    if platform.system() != "Windows":
        print("[warn] TTS via System.Speech is Windows-only; skipping audio synthesis.", file=sys.stderr)
        return False
    try:
        with tempfile.TemporaryDirectory() as td:
            jobs_path = Path(td) / "jobs.json"
            script_path = Path(td) / "tts.ps1"
            jobs_path.write_text(json.dumps(jobs, ensure_ascii=False), encoding="utf-8")
            script_path.write_text(
                "param([string]$JobsPath)\n"
                "$ErrorActionPreference = 'Stop'\n"
                "Add-Type -AssemblyName System.Speech\n"
                "$jobs = Get-Content -Raw -Encoding UTF8 -Path $JobsPath | ConvertFrom-Json\n"
                "foreach ($j in $jobs) {\n"
                "  $s = New-Object System.Speech.Synthesis.SpeechSynthesizer\n"
                "  try {\n"
                "    try { $s.SelectVoice($j.voice) } catch { }\n"
                "    $s.SetOutputToWaveFile($j.path)\n"
                "    $s.Speak($j.text)\n"
                "  } finally { $s.Dispose() }\n"
                "}\n",
                encoding="utf-8",
            )
            proc = subprocess.run(
                ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script_path), str(jobs_path)],
                capture_output=True,
                text=True,
                timeout=300,
            )
            if proc.returncode != 0:
                print("[warn] TTS failed:", proc.stderr[-600:], file=sys.stderr)
                return False
            missing = [j["path"] for j in jobs if not Path(j["path"]).exists() or Path(j["path"]).stat().st_size < 1000]
            if missing:
                print(f"[warn] TTS produced no audio for {len(missing)} job(s): {missing[0]}", file=sys.stderr)
                return False
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] TTS unavailable: {exc}", file=sys.stderr)
        return False
    return True


async def main_async(args: argparse.Namespace) -> int:
    out_dir = Path(args.out)
    if out_dir.exists() and args.clean:
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = build_tasks(allow_eval_overlap=args.allow_eval_overlap)
    print(f"tasks: {len(tasks)} (train={sum(1 for t in tasks if t['split'] == 'train')}, eval={sum(1 for t in tasks if t['split'] == 'eval')})")
    frames_index: dict[str, str] = {}
    all_records: list[dict[str, Any]] = []
    for i, task in enumerate(tasks):
        recs = await collect_trajectory(
            task,
            out_dir,
            out_dir / "images",
            frames_index,
            with_prev_frame=args.prev_frame,
            with_chunks=args.chunks,
        )
        if task["modality"] == "audio":
            voice = "Microsoft Huihui Desktop" if task["lang"] == "zh" else "Microsoft Zira Desktop"
            digest = hashlib.sha1((task["task"] + task["lang"]).encode("utf-8")).hexdigest()[:12]
            rel = f"audio/{digest}.wav"
            for r in recs:
                r["audio"] = rel
                r["audio_voice"] = voice
        all_records.extend(recs)
        print(f"  [{i + 1:02d}/{len(tasks)}] {task['task_id']} {task['split']:<5} {task['modality']:<5} {task['task'][:60]} -> {len(recs)} step(s)")

    # Audio synthesis for unique audio-task texts.
    (out_dir / "audio").mkdir(parents=True, exist_ok=True)
    audio_jobs: dict[str, dict[str, str]] = {}
    for r in all_records:
        if r.get("audio"):
            audio_jobs[r["audio"]] = {"voice": r["audio_voice"], "text": r["instruction"], "path": str((out_dir / r["audio"]).resolve())}
    if audio_jobs:
        ok = synthesize_speech(list(audio_jobs.values()))
        if not ok:
            for r in all_records:
                r["audio"] = None
                r["modality"] = "text"
    # Drop voice field from final records (keep dataset clean).
    for r in all_records:
        r.pop("audio_voice", None)

    train = [r for r in all_records if r["split"] == "train"]
    evals = [r for r in all_records if r["split"] == "eval"]
    (out_dir / "train.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train) + "\n", encoding="utf-8")
    (out_dir / "eval.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in evals) + "\n", encoding="utf-8")
    meta = {
        "name": "openskydive-virtual-expert-v2" if (args.prev_frame or args.chunks) else "openskydive-virtual-expert-v1",
        "tasks": len(tasks),
        "allow_eval_overlap": args.allow_eval_overlap,
        "train_records": len(train),
        "eval_records": len(evals),
        "single_records": sum(1 for r in all_records if r.get("target_kind", "single") == "single"),
        "chunk_records": sum(1 for r in all_records if r.get("target_kind") == "chunk"),
        "prev_frame_records": sum(1 for r in all_records if r.get("prev_image")),
        "unique_frames": len(frames_index),
        "audio_records": sum(1 for r in all_records if r.get("audio")),
        "audio_files": len({r["audio"] for r in all_records if r.get("audio")}),
        "screen_size": [1280, 800],
        "license": "Apache-2.0",
        "generator": "training/generate_virtual_dataset.py (scripted expert planner on the virtual demo desktop)",
        "features": {"prev_frame": bool(args.prev_frame), "action_chunks": bool(args.chunks)},
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(meta, indent=2, ensure_ascii=False))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="training/data/virtual")
    parser.add_argument("--clean", action="store_true", help="Delete the existing output directory before generation")
    parser.add_argument("--allow-eval-overlap", action="store_true", help="Reproduce the original split with repeated annotation prompts")
    parser.add_argument("--prev-frame", action="store_true", help="Add prev_image (observation t-1) for temporal context")
    parser.add_argument("--chunks", action="store_true", help="Add VLA-style 2-action chunk records (target_kind=chunk)")
    return asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
