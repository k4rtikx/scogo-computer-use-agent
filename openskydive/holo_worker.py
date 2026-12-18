"""Private local Holo process. Read framed RGB and return only coordinates and diagnostics."""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .local_worker import exit_with_parent

_MAX_HEADER = 32 * 1024
MAX_PIXELS = 32 * 1024 * 1024
WORKER_FAILURES = {
    "checkpoint", "dependencies", "cuda", "out_of_memory", "model", "system_memory", "dll",
    "permission", "nf4_options", "missing_dependency",
}
LOAD_STAGES = (
    "libraries", "torch", "transformers", "qwen", "cuda", "processor", "quantization", "weights", "finalizing",
)
# Both sides of the pipe validate these identifiers. Never report arbitrary import
# names, exception text, or paths from the user's environment.
DEPENDENCIES = {
    "PIL", "torch", "torchvision", "torchaudio", "transformers", "accelerate", "bitsandbytes", "peft",
    "huggingface_hub", "tokenizers", "safetensors", "sentencepiece", "numpy", "scipy", "sklearn",
    "librosa", "cv2", "triton", "packaging", "_ctypes", "_ssl", "_lzma", "_bz2", "_sqlite3",
}


def valid_size(width: int, height: int) -> bool:
    return all(type(x) is int and 0 < x <= 16384 for x in (width, height)) and width * height <= MAX_PIXELS


def _receive() -> dict[str, Any]:
    source = sys.stdin.buffer
    header = source.readline(_MAX_HEADER)
    if not header:
        os._exit(0)
    if not header.endswith(b"\n"):
        raise ValueError("Invalid frame header")
    request = json.loads(header)
    if request.get("op") == "locate":
        width, height = request["size"]
        if not valid_size(width, height) or not isinstance(request["label"], str) or len(request["label"]) > 1024:
            raise ValueError("Invalid frame")
        size = width * height * 3
        request["rgb"] = source.read(size)
        if len(request["rgb"]) != size:
            raise ValueError("Truncated image")
    return request


def _memory() -> dict[str, int]:
    import torch

    cuda = torch.cuda
    return {
        "allocated_mib": cuda.memory_allocated() // 2**20,
        "reserved_mib": cuda.memory_reserved() // 2**20,
        "total_mib": cuda.get_device_properties(0).total_memory // 2**20,
    }


def _causes(exc: BaseException) -> Iterator[BaseException]:
    for _ in range(5):
        yield exc
        cause = exc.__cause__ or (None if exc.__suppress_context__ else exc.__context__)
        if cause is None:
            break
        exc = cause


def import_dependency(exc: Exception) -> str | None:
    """Prefer the underlying import when Transformers wraps a missing module."""
    result = None
    for cause in _causes(exc):
        if isinstance(cause, ImportError) and isinstance(cause.name, str):
            name = cause.name.partition(".")[0]
            if name in DEPENDENCIES:
                result = name
    return result


def os_error_code(exc: Exception) -> int | None:
    """Return a numeric OS error without forwarding exception strings or file paths."""
    for cause in _causes(exc):
        if isinstance(cause, OSError):
            code = getattr(cause, "winerror", None) or cause.errno
            if type(code) is int:
                return code
        if os.name == "nt" and isinstance(cause, ImportError) and "DLL load failed" in str(cause):
            # CPython can discard winerror when importing a .pyd. Match only known
            # localized system messages so a low commit limit has its own remedy.
            try:
                from ctypes import FormatError
            except ImportError:
                continue
            for code in (1455, 8, 14, 5, 126, 127, 193, 1114):
                if str(cause).rstrip().endswith(": " + FormatError(code).strip()):
                    return code
    return None


def failure_reason(exc: Exception) -> str:
    code = os_error_code(exc)
    causes = tuple(_causes(exc))
    if any(isinstance(e, PermissionError) for e in causes) or (os.name == "nt" and code == 5):
        return "permission"
    if any(isinstance(e, MemoryError) for e in causes) or code == 12 or (os.name == "nt" and code in {8, 14, 1455}):
        return "system_memory"
    if os.name == "nt" and code in {126, 127, 193, 1114}:
        return "dll"
    # Windows may raise ImportError without winerror when loading native extensions.
    if any(isinstance(e, ImportError) and "DLL load failed" in str(e) for e in causes):
        return "dll"
    if any(type(e).__name__ == "OutOfMemoryError" or "out of memory" in str(e).lower() for e in causes):
        return "out_of_memory"
    for cause in reversed(causes):
        if isinstance(cause, ImportError):
            if isinstance(cause, ModuleNotFoundError) and isinstance(cause.name, str) and cause.name in DEPENDENCIES:
                return "missing_dependency"
            return "dependencies"
    if "Holo NF4 requires" in str(exc):
        return "nf4_options"
    if "CUDA with bfloat16" in str(exc):
        return "cuda"
    if isinstance(exc, (ValueError, OSError)):
        return "checkpoint"
    return "model"


def main() -> int:
    # No library progress bar, native print or downloaded model output belongs on the reply pipe.
    replies = os.fdopen(os.dup(sys.stdout.fileno()), "wb", buffering=0)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())

    def send(**message: Any) -> None:
        replies.write(json.dumps(message, separators=(",", ":")).encode("ascii") + b"\n")

    exit_with_parent()
    try:
        request = _receive()
        if request["op"] != "load":
            return 2
        options = request["options"]
        if not (Path(options["model_dir"]).expanduser() / "config.json").is_file():
            send(error="checkpoint")
            return 1
        send(stage="libraries")
        from PIL import Image

        from .holo_grounding import HoloLocator

        locator = HoloLocator(**options, on_stage=lambda stage: send(stage=stage))
        locator.preload()
        send(ready=True, **_memory())
        while True:
            request = _receive()
            if request["op"] != "locate":
                return 2
            with Image.frombytes("RGB", tuple(request["size"]), request.pop("rgb")) as image:
                point = locator.locate(image, request["label"])
            send(id=request["id"], point=point, **_memory())
            del request, image
    except Exception as exc:  # No paths, user text, images or tracebacks on the wire.
        send(error=failure_reason(exc), os_error=os_error_code(exc), dependency=import_dependency(exc))
        return 1


if __name__ == "__main__":
    sys.exit(main())
