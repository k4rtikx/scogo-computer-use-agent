"""Warm up a local vLLM L2 server (vision + audio encoders) after startup.

The first multimodal request to a freshly started vLLM server includes kernel
JIT / encoder warm-up (observed ~1.7s for the first audio request vs ~215ms
warm). ``serve_l2_vllm.sh`` runs this script automatically once /v1/models is
ready. Uses only stdlib + Pillow (present in the vllm venv).

    python training/warmup_l2.py --base-url http://127.0.0.1:8000/v1 --model local-omni
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import struct
import sys
import time
import urllib.request
import wave
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from openskydive.compact import SYSTEM_PROMPT_COMPACT  # noqa: E402


def _synthetic_image_data_url() -> str:
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (640, 400), (24, 28, 34))
    draw = ImageDraw.Draw(img)
    draw.rectangle((20, 20, 140, 70), fill=(70, 90, 120))
    draw.rectangle((240, 160, 420, 260), fill=(200, 200, 205))
    draw.text((24, 80), "OpenSkydive warmup", fill=(230, 230, 230))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _synthetic_wav_b64() -> str:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        frames = bytearray()
        for i in range(int(16000 * 0.3)):
            sample = int(1200 * math.sin(2 * math.pi * 220.0 * i / 16000.0))
            frames.extend(struct.pack("<h", sample))
        wf.writeframes(bytes(frames))
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _post(url: str, payload: dict, timeout: float) -> tuple[int, str, float]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    # Bypass any system HTTP proxy: the server is local (127.0.0.1).
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    t0 = time.perf_counter()
    with opener.open(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", "replace")
        status = resp.status
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return status, raw, latency_ms


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="local-omni")
    parser.add_argument("--timeout", type=float, default=60.0)
    args = parser.parse_args(argv)
    url = args.base_url.rstrip("/") + "/chat/completions"
    image_url = _synthetic_image_data_url()
    audio_b64 = _synthetic_wav_b64()
    common = {"model": args.model, "temperature": 0.0, "max_tokens": 16, "stream": False}
    requests = [
        (
            "vision",
            [
                {"role": "system", "content": SYSTEM_PROMPT_COMPACT},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": image_url}},
                        {
                            "type": "text",
                            "text": "Task: Warm up.\nScreen size: 640x400 pixels.\nWhat is the next action? Reply with one compact command line only.",
                        },
                    ],
                },
            ],
        ),
        (
            "audio+vision",
            [
                {"role": "system", "content": SYSTEM_PROMPT_COMPACT},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": image_url}},
                        {"type": "input_audio", "input_audio": {"data": audio_b64, "format": "wav"}},
                        {
                            "type": "text",
                            "text": "Listen to the spoken instruction in the audio clip and act on the screenshot.\nScreen size: 640x400 pixels.\nWhat is the next action? Reply with one compact command line only.",
                        },
                    ],
                },
            ],
        ),
    ]
    ok = True
    for name, messages in requests:
        payload = dict(common, messages=messages)
        try:
            status, raw, latency_ms = _post(url, payload, args.timeout)
            try:
                data = json.loads(raw)
                content = data.get("choices", [{}])[0].get("message", {}).get("content")
            except ValueError:
                content = raw[:160]
            print(f"warmup[{name}] status={status} {latency_ms:.0f}ms content={content!r}", flush=True)
            ok = ok and status == 200
        except Exception as exc:  # noqa: BLE001
            print(f"warmup[{name}] failed: {type(exc).__name__}: {exc}", flush=True)
            ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
