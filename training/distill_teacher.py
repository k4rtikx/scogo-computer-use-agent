"""Distill action labels from a stronger vision teacher into OpenSkydive's JSONL format.

Supports any OpenSkydive provider plus a generic CLI command teacher:
  --teacher openai     OpenAI-compatible /chat/completions (OpenAI, proxies, vLLM, ...)
  --teacher anthropic  Anthropic Messages API
  --teacher gemini     Google Gemini generateContent
  --teacher command    Run a CLI command template per sample (e.g. agy, a local script)

Examples:
  export TEACHER_API_KEY=...          # or provider default env (OPENAI_API_KEY, ...)
  # Rows in eval.jsonl already have expert targets: pass --relabel to overwrite them.
  python training/distill_teacher.py --teacher openai --model gpt-6.3-astra \\
      --tasks training/data/virtual/eval.jsonl --relabel --limit 20 --out training/data/distilled

  python training/distill_teacher.py --teacher gemini --model gemini-2.5-flash \\
      --tasks training/data/virtual/eval.jsonl --relabel --limit 20 --out training/data/distilled

  # Generic CLI teacher: {prompt} includes task, history, screen size and absolute image path.
  python training/distill_teacher.py --teacher command \\
      --command 'agy -p {prompt} --model gemini-4-carbon-high --mode plan' \\
      --tasks training/data/virtual/eval.jsonl --relabel --limit 20 --out training/data/distilled

Template placeholders: {prompt}, {task}, {history}, {image} / {image_path},
{step}, {width}, {height}, {screen_size}. Unknown braces are left untouched,
and if no placeholder is present the prompt is appended as the final argument.

Input JSONL rows need at least {"task", "image"} and may contain "history",
"category", "lang", "split". Output rows use the same schema as
training/generate_virtual_dataset.py so train_lora.py can mix them directly.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterator

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from PIL import Image

from openskydive.actions import ActionError, ParsedPlan, parse_plan
from openskydive.config import PROVIDER_DEFAULTS, Settings
from openskydive.providers.base import ACTION_SCHEMA_DOC, PlanContext
from openskydive.providers.factory import create_provider


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_rows(path: Path, fallback_name: str | None = None) -> list[dict[str, Any]]:
    candidates: list[Path] = []
    if path.is_dir():
        for name in ("tasks.jsonl", "train.jsonl", "eval.jsonl"):
            candidates.append(path / name)
        rows: list[dict[str, Any]] = []
        base = path
    else:
        candidates = [path]
        base = path.parent
    rows = []
    for p in candidates:
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            # Remember where relative media paths came from.
            row.setdefault("_base", str(base))
            rows.append(row)
    if not rows and fallback_name:
        raise SystemExit(f"no rows found in {path} (expected {fallback_name})")
    return rows


class CommandTeacherError(RuntimeError):
    """The generic CLI command teacher failed, timed out, or produced bad output."""


COMMAND_PLACEHOLDER_RE = re.compile(
    r"\{(prompt|task|history|image|image_path|step|width|height|screen_size)\}"
)


def _snippet(text: Any, limit: int = 400) -> str:
    if text is None:
        return ""
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")
    collapsed = " ".join(str(text).split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: max(0, limit - 3)] + "..."


def split_command_template(template: str) -> list[str]:
    """Tokenize a command template, preserving quoted arguments and Windows paths."""
    tokens: list[str] = []
    buf: list[str] = []
    quote: str | None = None
    started = False
    i = 0
    n = len(template)
    while i < n:
        ch = template[i]
        if quote is not None:
            if ch == "\\" and i + 1 < n and template[i + 1] == quote:
                buf.append(quote)
                i += 2
                continue
            if ch == quote:
                quote = None
                i += 1
                continue
            buf.append(ch)
            i += 1
        else:
            if ch in "\"'":
                quote = ch
                started = True
                i += 1
            elif ch.isspace():
                if started:
                    tokens.append("".join(buf))
                    buf = []
                    started = False
                i += 1
            elif ch == "\\" and i + 1 < n and template[i + 1] in {" ", '"', "'"}:
                buf.append(template[i + 1])
                started = True
                i += 2
            else:
                buf.append(ch)
                started = True
                i += 1
    if quote is not None:
        raise CommandTeacherError(f"unterminated quote in --command template: {template!r}")
    if started:
        tokens.append("".join(buf))
    return tokens


def _format_history(history: Any) -> str:
    lines: list[str] = []
    for item in history or []:
        if isinstance(item, dict):
            item = item.get("text") or item.get("description") or json.dumps(item, ensure_ascii=False)
        lines.append(f"- {item}")
    return "\n".join(lines)


def build_command_prompt(
    task: str,
    history: list[Any] | None,
    step: int,
    image_path: str,
    width: int,
    height: int,
) -> str:
    history_text = _format_history(history)
    parts = [
        "You are an OpenSkydive computer-use teacher labeling the next GUI action from a screenshot.",
        f"Screen resolution: {width}x{height}. Current step: {step}.",
        "",
        f"Task: {task}",
        "",
        "Previous steps:\n" + (history_text if history_text else "(none)"),
        "",
        f"Screenshot (absolute path): {image_path}",
        "Open or view the screenshot file at the path above if your CLI can access local files.",
        "",
        ACTION_SCHEMA_DOC,
        "",
        'Reply with ONE JSON object: {"thought": "...", "message": "...", "action": {...}}',
    ]
    return "\n".join(parts)


def iter_json_objects(text: str) -> Iterator[str]:
    """Yield balanced top-level JSON object substrings in order."""
    if not isinstance(text, str):
        return
    index = 0
    length = len(text)
    while index < length:
        start = text.find("{", index)
        if start == -1:
            return
        depth = 0
        in_str = False
        escaped = False
        cursor = start
        while cursor < length:
            ch = text[cursor]
            if in_str:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    yield text[start : cursor + 1]
                    index = cursor + 1
                    break
            cursor += 1
        else:
            return


def extract_first_plan(text: str, width: int | None = None, height: int | None = None) -> ParsedPlan:
    """Extract the first valid OpenSkydive action JSON object from command stdout."""
    if not isinstance(text, str) or not text.strip():
        raise ActionError("command teacher returned empty output")
    try:
        return parse_plan(text, width, height)
    except ActionError:
        pass
    for candidate in iter_json_objects(text):
        try:
            return parse_plan(candidate, width, height)
        except ActionError:
            continue
    raise ActionError("no valid OpenSkydive action JSON object found in command output")


def _prepare_command_argv(argv: list[str]) -> list[str]:
    if not argv:
        raise CommandTeacherError("--command template is empty")
    if os.name != "nt":
        return argv
    executable = argv[0]
    resolved = shutil.which(executable)
    if resolved is None and not Path(executable).exists():
        return argv  # subprocess will raise a useful FileNotFoundError
    target = resolved or executable
    if target.lower().endswith((".cmd", ".bat")):
        # cmd.exe cannot launch batch files directly; flatten newlines in args
        # so prompts cannot be split into extra cmd commands.
        safe_args = [str(arg).replace("\r", " ").replace("\n", " ") for arg in argv[1:]]
        command_line = subprocess.list2cmdline([target, *safe_args])
        comspec = os.environ.get("COMSPEC", "cmd.exe")
        return [comspec, "/d", "/s", "/c", command_line]
    return [target, *argv[1:]]


def run_command_teacher(
    command_template: str,
    *,
    task: str,
    history: list[Any] | None,
    step: int,
    image_path: str,
    width: int,
    height: int,
    timeout: float = 120.0,
) -> ParsedPlan:
    """Run one CLI teacher command for a sample and parse its action JSON."""
    template = (command_template or "").strip()
    if not template:
        raise CommandTeacherError("--teacher command requires a non-empty --command template")
    absolute_image = str(Path(image_path).resolve())
    prompt = build_command_prompt(task, history, step, absolute_image, width, height)
    values = {
        "prompt": prompt,
        "task": str(task),
        "history": _format_history(history),
        "image": absolute_image,
        "image_path": absolute_image,
        "step": str(step),
        "width": str(width),
        "height": str(height),
        "screen_size": f"{width}x{height}",
    }
    try:
        tokens = split_command_template(template)
    except CommandTeacherError:
        raise
    if not tokens:
        raise CommandTeacherError("--command template is empty")
    has_placeholder = bool(COMMAND_PLACEHOLDER_RE.search(template))
    argv = [COMMAND_PLACEHOLDER_RE.sub(lambda match: values[match.group(1)], token) for token in tokens]
    if not has_placeholder:
        # Be forgiving for templates like `--command 'my-teacher-script'`.
        argv.append(prompt)
    argv = _prepare_command_argv(argv)
    timeout_value = float(timeout) if timeout and float(timeout) > 0 else 120.0
    try:
        proc = subprocess.run(
            argv,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_value,
        )
    except subprocess.TimeoutExpired as exc:
        partial = _snippet(exc.stderr or exc.stdout or "")
        suffix = f" (partial output: {partial})" if partial else ""
        raise CommandTeacherError(
            f"command teacher timed out after {timeout_value:g}s{suffix}; pass --timeout to raise the limit"
        ) from exc
    except (OSError, ValueError) as exc:
        raise CommandTeacherError(
            f"failed to launch command teacher ({argv[0]!r}): {exc}. "
            "Check the executable path and --command quoting."
        ) from exc
    stdout = proc.stdout or ""
    stderr = proc.stderr or ""
    if proc.returncode != 0:
        detail = _snippet(stderr) or _snippet(stdout) or "(no output)"
        raise CommandTeacherError(f"command teacher exited with code {proc.returncode}: {detail}")
    try:
        return extract_first_plan(stdout, width, height)
    except ActionError as exc:
        raise CommandTeacherError(
            f"command teacher output did not contain a valid OpenSkydive action JSON: {exc}; "
            f"stdout={_snippet(stdout, 300)!r} stderr={_snippet(stderr, 200)!r}"
        ) from exc


def plan_action_key(plan: ParsedPlan) -> str:
    return json.dumps(plan.action.to_dict(), sort_keys=True, ensure_ascii=False)


def select_majority_plan(plans: list[ParsedPlan], threshold: float = 0.6) -> tuple[ParsedPlan | None, float]:
    """Pick the majority action across N teacher votes (self-consistency filter)."""
    if not plans:
        return None, 0.0
    counts: dict[str, int] = {}
    first: dict[str, ParsedPlan] = {}
    for plan in plans:
        key = plan_action_key(plan)
        counts[key] = counts.get(key, 0) + 1
        first.setdefault(key, plan)
    best_key, best_count = max(counts.items(), key=lambda kv: (kv[1], kv[0]))
    agreement = best_count / float(len(plans))
    if agreement + 1e-9 < float(threshold):
        return None, agreement
    return first[best_key], agreement


async def distill(args: argparse.Namespace) -> int:
    teacher = args.teacher
    provider = None
    command_template: str | None = None
    if teacher == "command":
        command_template = (getattr(args, "command", None) or "").strip()
        if not command_template:
            raise SystemExit(
                "--teacher command requires --command '<template>', e.g. "
                "--command 'agy -p {prompt} --model gemini-4-carbon-high --mode plan'"
            )
        model = args.model or os.environ.get("TEACHER_MODEL") or "command"
        log(f"teacher: command · {model} · {_snippet(command_template, 120)}")
    else:
        defaults = PROVIDER_DEFAULTS[teacher]
        model = args.model or os.environ.get("TEACHER_MODEL") or defaults["model"]
        base_url = args.base_url or os.environ.get("TEACHER_BASE_URL") or ""
        api_key = args.api_key or os.environ.get("TEACHER_API_KEY") or os.environ.get(defaults["api_key_env"], "")
        if not api_key and teacher != "mock":
            raise SystemExit(f"missing teacher API key: set TEACHER_API_KEY or {defaults['api_key_env']}")
        settings = Settings(provider=teacher, model=model, base_url=base_url, api_key=api_key, policy="balanced")
        provider = create_provider(settings)
        log(f"teacher: {teacher} · {model} · {settings.effective_base_url or 'default'}")

    rows = load_rows(Path(args.tasks))
    if not args.relabel:
        rows = [r for r in rows if not r.get("target")]
    if args.limit:
        rows = rows[: args.limit]
    if not rows:
        log("nothing to label (all rows already have targets; pass --relabel to overwrite)")
        return 0

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    images_out = out_dir / "images"
    images_out.mkdir(exist_ok=True)
    records: list[dict[str, Any]] = []
    failures = 0
    vote_rejected = 0
    t0 = time.time()
    for i, row in enumerate(rows):
        base = Path(row.get("_base", "."))
        img_path = Path(row["image"])
        if not img_path.is_absolute():
            img_path = base / img_path
        if not img_path.exists():
            failures += 1
            log(f"  [{i + 1}/{len(rows)}] {row.get('id', '?')}: missing image {img_path}")
            continue
        try:
            with Image.open(img_path) as im:
                screen = im.convert("RGB")
        except Exception as exc:  # noqa: BLE001
            failures += 1
            log(f"  [{i + 1}/{len(rows)}] {row.get('id', '?')}: unreadable image ({exc})")
            continue
        task_text = row["task"]
        history = row.get("history") or []
        if history:
            task_text += "\n\nPrevious steps:\n" + "\n".join(f"- {h}" for h in history)
        ctx = PlanContext(
            task=task_text,
            step=int(row.get("step", 1)),
            screen=screen,
            screen_size=screen.size,
            metadata={"mode": "real"},
            action_speed="balanced",
        )
        started = time.perf_counter()
        votes = max(1, int(getattr(args, "votes", 1) or 1))
        vote_plans: list[ParsedPlan] = []
        last_error: Exception | None = None
        for _vote in range(votes):
            try:
                if teacher == "command":
                    plan = await asyncio.to_thread(
                        run_command_teacher,
                        command_template or "",
                        task=row["task"],
                        history=history,
                        step=int(row.get("step", 1)),
                        image_path=str(img_path.resolve()),
                        width=screen.size[0],
                        height=screen.size[1],
                        timeout=float(getattr(args, "timeout", 120.0)),
                    )
                else:
                    plan = await provider.plan(ctx)
                vote_plans.append(plan)
            except Exception as exc:  # noqa: BLE001
                last_error = exc
        if not vote_plans:
            failures += 1
            log(f"  [{i + 1}/{len(rows)}] {row.get('id', '?')}: teacher error: {type(last_error).__name__}: {last_error}")
            continue
        threshold = float(getattr(args, "vote_threshold", 0.6))
        plan, agreement = select_majority_plan(vote_plans, threshold=threshold)
        if plan is None:
            vote_rejected += 1
            failures += 1
            log(
                f"  [{i + 1}/{len(rows)}] {row.get('id', '?')}: teacher votes disagreed "
                f"({len(vote_plans)} votes, best agreement {agreement:.2f} < {threshold:.2f})"
            )
            continue
        latency_ms = round((time.perf_counter() - started) * 1000 / max(1, len(vote_plans)), 1)
        # Copy/dedupe the frame into the output directory.
        raw_bytes = img_path.read_bytes()
        digest = hashlib.sha1(raw_bytes).hexdigest()[:16]
        img_rel = f"images/{digest}{img_path.suffix.lower() or '.jpg'}"
        target_path = out_dir / img_rel
        if not target_path.exists():
            try:
                shutil.copyfile(img_path, target_path)
            except Exception:
                screen.save(target_path, format="JPEG", quality=90)
        rec = {
            "id": row.get("id") or f"teacher-{i:04d}",
            "task_id": row.get("task_id") or row.get("id") or f"teacher-{i:04d}",
            "split": row.get("split") or "distilled",
            "category": row.get("category", "unknown"),
            "lang": row.get("lang", "en"),
            "modality": "text",
            "task": row["task"],
            "instruction": row["task"],
            "image": img_rel,
            "audio": None,
            "history": history,
            "target": plan.to_dict(),
            "step": row.get("step", 1),
            "screen_size": list(screen.size),
            "teacher": {
                "provider": teacher,
                "model": model,
                "latency_ms": latency_ms,
                "votes": len(vote_plans),
                "vote_agreement": round(agreement, 3),
            },
        }
        records.append(rec)
        if (i + 1) % 5 == 0 or i + 1 == len(rows):
            log(f"  labelled {i + 1}/{len(rows)} · ok={len(records)} failed={failures} · {latency_ms:.0f} ms last")
    out_path = out_dir / "distilled.jsonl"
    out_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + ("\n" if records else ""), encoding="utf-8")
    meta = {
        "teacher": teacher,
        "model": model,
        "requests": len(rows),
        "labelled": len(records),
        "failed": failures,
        "vote_rejected": vote_rejected,
        "votes": max(1, int(getattr(args, "votes", 1) or 1)),
        "vote_threshold": float(getattr(args, "vote_threshold", 0.6)),
        "input": str(args.tasks),
        "latency_s": round(time.time() - t0, 1),
    }
    if command_template:
        meta["command"] = command_template
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    log(json.dumps(meta, ensure_ascii=False))
    if provider is not None:
        await provider.aclose()
    return 0 if records else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--teacher", choices=["openai", "anthropic", "gemini", "command"], default="openai")
    parser.add_argument("--model", default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument(
        "--command",
        default=None,
        help=(
            "Command template for --teacher command. Placeholders: {prompt}, {task}, {history}, "
            "{image}/{image_path}, {step}, {width}, {height}, {screen_size}. "
            "Example: 'agy -p {prompt} --model gemini-4-carbon-high --mode plan'"
        ),
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="Per-sample timeout in seconds for --teacher command (default: 120)",
    )
    parser.add_argument("--tasks", required=True, help="JSONL file or dataset directory")
    parser.add_argument("--out", default="training/data/distilled")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--relabel", action="store_true", help="Re-label rows that already have targets")
    parser.add_argument("--votes", type=int, default=1, help="Sample the teacher N times and keep only the majority action (self-consistency)")
    parser.add_argument("--vote-threshold", type=float, default=0.6, help="Minimum majority agreement in [0,1] for --votes > 1 (default 0.6)")
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be > 0")
    if args.votes < 1:
        parser.error("--votes must be >= 1")
    if not (0.0 < args.vote_threshold <= 1.0):
        parser.error("--vote-threshold must be in (0, 1]")
    return asyncio.run(distill(args))


if __name__ == "__main__":
    raise SystemExit(main())
