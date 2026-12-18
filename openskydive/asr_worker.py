"""Private CPU speech service. The daemon supplies a one-use configuration over stdin."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from typing import Callable

from .local_worker import exit_with_parent


async def serve(port: int, token: str, download: bool, report: Callable[[str], None]) -> None:
    from aiohttp import web

    from .config import Settings
    from .gateway import AdapterRegistry, create_gateway_app
    from .gateway.streaming_asr import (
        cached_sensevoice_dir, default_sherpa_models_dir, ensure_sensevoice_models, sherpa_onnx_installed,
    )
    from .gateway.stt import GatewaySTT

    if not sherpa_onnx_installed():
        report("dependencies")
        return
    root = cached_sensevoice_dir()
    if root is None:
        if not download:
            report("models")
            return
        report("downloading")
        root = default_sherpa_models_dir()
        try:
            ensure_sensevoice_models(root)
        except Exception:
            report("download")
            return
    report("loading")
    stt = GatewaySTT(backend="sensevoice", sherpa_dir=str(root))
    if not stt.preload():
        report("model")
        return
    app = create_gateway_app(Settings(), registry=AdapterRegistry(), auth_tokens={token}, stt=stt)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    try:
        try:
            await web.TCPSite(runner, "127.0.0.1", port, reuse_address=False).start()
        except OSError:
            report("port")
            return
        report("listening")
        await asyncio.Event().wait()
    finally:
        await runner.cleanup()


def main() -> None:
    # Keep progress bars and native-library output away from the control pipe.
    control = os.fdopen(os.dup(sys.stdout.fileno()), "wb", buffering=0)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    exit_with_parent()

    def report(state: str) -> None:
        control.write(state.encode("ascii") + b"\n")

    try:
        request = json.loads(sys.stdin.buffer.readline(1024))
        token = request["token"]
        if not isinstance(token, str) or len(token) < 32:
            return
        asyncio.run(serve(int(request["port"]), token, request.get("download") is True, report))
    except ImportError:
        report("dependencies")
    except Exception:
        report("model")


if __name__ == "__main__":
    main()
