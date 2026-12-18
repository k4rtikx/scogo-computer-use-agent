"""Run a Codex CLI model (e.g. GPT-6.3-Astra at max reasoning) as a teacher.

The Codex CLI is authenticated with the user's ChatGPT account, so this lets
``distill_teacher.py --teacher command`` use frontier vision models on real
screenshots without a separate API key:

    python training/distill_teacher.py --teacher command \\
      --command 'python training/codex_teacher.py --model gpt-6.3-astra --effort max --image {image} --prompt {prompt}' \\
      --tasks training/data/real_desktop/train.jsonl --relabel \\
      --out training/data/distilled_astra --timeout 300

The wrapper invokes ``codex exec`` in an isolated temporary directory with
``--ignore-user-config --ephemeral --skip-git-repo-check -s read-only``, attaches
the screenshot with ``-i``, reads the final assistant message via ``-o`` and
prints it to stdout (clean JSON action when the model followed the schema).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Iterator

DEFAULT_MODEL = "gpt-6.3-astra"
DEFAULT_EFFORT = "max"
CODEX_ENV_VAR = "CODEX_CLI_PATH"


def find_codex(explicit: str | None = None) -> str:
    """Locate the Codex CLI executable (explicit path, env, PATH or app package)."""
    candidates: list[str] = []
    if explicit:
        candidates.append(explicit)
    env = os.environ.get(CODEX_ENV_VAR)
    if env:
        candidates.append(env)
    found = shutil.which("codex")
    if found:
        candidates.append(found)
    if os.name == "nt":
        roots = [
            Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "WindowsApps",
            Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WindowsApps",
        ]
        for root in roots:
            try:
                for path in sorted(root.glob("OpenAI.Codex_*/app/resources/codex.exe"), reverse=True):
                    candidates.append(str(path))
            except OSError:
                continue
        # WindowsApps often denies directory listing; derive the installed path
        # from the Codex config file (it references the app package directory).
        codex_home = Path(os.environ.get("CODEX_HOME", str(Path.home() / ".codex")))
        config_file = codex_home / "config.toml"
        try:
            text = config_file.read_text(encoding="utf-8", errors="replace")
            for match in re.finditer(r"([A-Za-z]:\\\\?[^\s\"']*WindowsApps\\\\?OpenAI\.Codex_[^\\/\s\"']+)", text):
                package = match.group(1).replace("\\\\", "\\").rstrip("\\")
                candidates.append(str(Path(package) / "app" / "resources" / "codex.exe"))
            for match in re.finditer(r"OpenAI\.Codex_[0-9A-Za-z._-]+", text):
                for root in roots:
                    candidates.append(str(root / match.group(0) / "app" / "resources" / "codex.exe"))
        except OSError:
            pass
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return candidate
    raise FileNotFoundError(
        "Codex CLI not found. Install it or pass --codex <path>, or set "
        f"{CODEX_ENV_VAR} to the codex executable."
    )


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


def extract_action_json(text: str) -> str | None:
    """Return the last JSON object containing an action/actions field."""
    if not text:
        return None
    stripped = text.strip()
    try:
        data = json.loads(stripped)
        if isinstance(data, dict) and (isinstance(data.get("action"), dict) or isinstance(data.get("actions"), list)):
            return json.dumps(data, ensure_ascii=False)
    except ValueError:
        pass
    picked: str | None = None
    for candidate in iter_json_objects(stripped):
        try:
            data = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(data, dict) and (isinstance(data.get("action"), dict) or isinstance(data.get("actions"), list)):
            picked = json.dumps(data, ensure_ascii=False)
    return picked


def _tail(text: str | None, limit: int = 400) -> str:
    if not text:
        return ""
    collapsed = " ".join(str(text).split())
    return collapsed if len(collapsed) <= limit else "..." + collapsed[-limit:]


def run_teacher(
    *,
    prompt: str,
    image_path: str,
    model: str = DEFAULT_MODEL,
    effort: str = DEFAULT_EFFORT,
    timeout: float = 240.0,
    codex_path: str | None = None,
) -> tuple[int, str, str]:
    """Run one codex exec call; return (returncode, stdout_text, stderr_text)."""
    codex = find_codex(codex_path)
    image = Path(image_path).expanduser()
    if not image.is_file():
        return 2, "", f"image not found: {image}"
    with tempfile.TemporaryDirectory(prefix="openskydive-codex-") as tmp:
        workdir = Path(tmp)
        out_file = workdir / "last_message.txt"
        cmd = [
            codex,
            "exec",
            "--ephemeral",
            "--skip-git-repo-check",
            "--ignore-user-config",
            "-s",
            "read-only",
            "-m",
            model,
            "-c",
            f'model_reasoning_effort="{effort}"',
            "-i",
            str(image.resolve()),
            "-o",
            str(out_file),
            prompt,
        ]
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(workdir),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=max(1.0, float(timeout)),
            )
        except subprocess.TimeoutExpired:
            return 1, "", f"codex teacher timed out after {timeout:g}s"
        except OSError as exc:
            return 1, "", f"failed to launch codex ({codex!r}): {exc}"
        message = ""
        if out_file.is_file():
            try:
                message = out_file.read_text(encoding="utf-8", errors="replace").strip()
            except OSError:
                message = ""
        if not message:
            message = (proc.stdout or "").strip()
        if proc.returncode != 0:
            detail = _tail(proc.stderr) or _tail(proc.stdout) or "(no output)"
            return proc.returncode, "", f"codex exec exited with {proc.returncode}: {detail}"
        action_json = extract_action_json(message)
        if action_json is not None:
            return 0, action_json + "\n", ""
        if message:
            return 0, message + "\n", ""
        return 1, "", f"codex returned no message; stderr={_tail(proc.stderr)!r}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prompt", default=None, help="Teacher prompt (use - to read from stdin)")
    parser.add_argument("--image", required=True, help="Screenshot path to attach with -i")
    parser.add_argument("--model", default=os.environ.get("CODEX_TEACHER_MODEL", DEFAULT_MODEL))
    parser.add_argument("--effort", default=os.environ.get("CODEX_TEACHER_EFFORT", DEFAULT_EFFORT))
    parser.add_argument("--timeout", type=float, default=240.0, help="Per-sample timeout in seconds")
    parser.add_argument("--codex", default=None, help="Path to the Codex CLI executable")
    parser.add_argument("--raw", action="store_true", help="Print the raw final message without JSON extraction")
    args = parser.parse_args(argv)

    prompt = args.prompt
    if prompt == "-" or prompt is None:
        prompt = sys.stdin.read()
    if not prompt or not prompt.strip():
        print("error: empty teacher prompt", file=sys.stderr)
        return 2

    rc, stdout_text, stderr_text = run_teacher(
        prompt=prompt,
        image_path=args.image,
        model=args.model,
        effort=args.effort,
        timeout=args.timeout,
        codex_path=args.codex,
    )
    if stderr_text:
        print(stderr_text, file=sys.stderr)
    if rc != 0:
        return rc
    if args.raw:
        print(stdout_text, end="")
    else:
        action = extract_action_json(stdout_text)
        print(action if action is not None else stdout_text, end="" if stdout_text.endswith("\n") else "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
