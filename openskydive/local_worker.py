"""Private pipes and process lifetime shared by the optional local model workers."""

from __future__ import annotations

import asyncio
from contextlib import suppress
import os
import subprocess
import sys
import threading


def worker_environment() -> dict[str, str]:
    # Pass runtime paths only. Model workers never inherit API keys or desktop configuration.
    env = {
        key: value for key, value in os.environ.items()
        if key.upper() in {
            "SYSTEMROOT", "WINDIR", "COMSPEC", "PATH", "PATHEXT", "HOME", "USERPROFILE",
            "LOCALAPPDATA", "APPDATA", "PROGRAMDATA", "PROGRAMFILES", "TEMP", "TMP", "TMPDIR",
            "LD_LIBRARY_PATH", "LANG", "LC_ALL", "VIRTUAL_ENV", "CUDA_PATH", "CUDA_HOME",
            "CUDA_VISIBLE_DEVICES", "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF", "OMP_NUM_THREADS",
        }
    }
    return {**env, "HF_HUB_OFFLINE": "1", "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"}


async def spawn_worker(module: str, env: dict[str, str]) -> asyncio.subprocess.Process:
    return await asyncio.create_subprocess_exec(
        sys.executable, "-u", "-m", module, env=env,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0, limit=4096,
    )


async def reap_worker(proc: asyncio.subprocess.Process) -> None:
    if proc.stdin:
        proc.stdin.close()
    try:
        await asyncio.wait_for(proc.wait(), 1.5)
    except asyncio.TimeoutError:
        with suppress(ProcessLookupError):
            proc.kill()
        await proc.wait()


def _watch_parent() -> None:
    """Notice EOF during loading or inference without holding stdin during a DLL import."""
    if os.name == "nt":
        import _winapi
        import msvcrt
        import time

        handle = msvcrt.get_osfhandle(sys.stdin.fileno())
        try:
            while True:
                time.sleep(0.25)
                _winapi.PeekNamedPipe(handle)
        except OSError:
            os._exit(0)
    else:
        import select

        watch = select.poll()
        watch.register(sys.stdin.fileno(), select.POLLHUP | select.POLLERR)
        watch.poll()
        os._exit(0)


def exit_with_parent() -> None:
    threading.Thread(target=_watch_parent, daemon=True, name="worker-parent").start()
