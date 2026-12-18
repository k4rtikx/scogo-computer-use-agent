"""Local E1 replay for the policy gateway. No desktop, microphone, or execution.

Supply a mono PCM16 16 kHz WAV asking to click the blue button on the right.
This measures instruction-end to proposal, never input dispatch or app success.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import json
import os
import time
import wave
from contextlib import AsyncExitStack
from pathlib import Path
from urllib.parse import urlsplit

import aiohttp
from PIL import Image, ImageDraw

from openskydive.client.gateway_client import GatewayClient
from openskydive.config import gateway_stt_ws_url, normalize_gateway_url
from openskydive.protocol.actions_v2 import action_norm1000_to_pixel
from openskydive.protocol.gateway_v1 import MAX_SPEECH_SAMPLES

SIZE = (960, 600)
HD_SIZE = (1920, 1080)
HD_TARGET = (1360, 350, 1635, 475)
RATE = 16000
CHUNK = 640
LANES = ("clip", "deferred", "native", "stream")
TARGET = (650, 245, 880, 355)
CLIP_TASK = "Listen to the spoken instruction in the audio clip and act on the screenshot."


def scene(tick: int, *, full_hd: bool = False) -> Image.Image:
    size, target = (HD_SIZE, HD_TARGET) if full_hd else (SIZE, TARGET)
    red = (280, 350, 555, 475) if full_hd else (80, 245, 310, 355)
    scale = 2 if full_hd else 1
    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle(red, 16, fill="red")
    draw.rounded_rectangle(target, 16, fill="blue")
    left = 25 * tick % 900
    draw.rectangle(tuple(x * scale for x in (left, 5, left + 40, 30)), fill="gray")
    return image


def load_pcm(path: Path, *, clip: bool = True) -> bytes:
    with wave.open(str(path)) as wav:
        if (wav.getframerate(), wav.getsampwidth(), wav.getnchannels()) != (RATE, 2, 1):
            raise ValueError("Provide mono PCM16 at 16 kHz")
        count = wav.getnframes()
        maximum = RATE * 6 if clip else MAX_SPEECH_SAMPLES
        if not RATE <= count <= maximum:
            raise ValueError(f"Supply an instruction lasting 1–{maximum // RATE} seconds")
        pcm = wav.readframes(count)
    if len(pcm) != count * 2 or not any(pcm):
        raise ValueError("Use a non-silent, complete instruction")
    return pcm


def loopback(address: str) -> str:
    parsed = urlsplit(normalize_gateway_url(address))
    if (parsed.hostname not in {"127.0.0.1", "::1", "localhost"} or parsed.scheme not in {"ws", "wss"}
            or parsed.username is not None or parsed.query or "#" in address):
        raise argparse.ArgumentTypeError("Local test endpoints only")
    return address


async def run_case(gateway: str, asr: str, pcm: bytes, lane: str, moving: bool, *, full_hd: bool = False) -> dict:
    if lane not in LANES:
        raise ValueError("Unknown replay lane")
    live = lane != "clip"
    stream = lane == "stream"
    deferred = lane == "deferred"
    final_tick = len(pcm) * 2 // RATE + 1 if moving else 0
    requesting = False
    frames = 0
    start = time.perf_counter()
    end = 0
    media = []
    partials = []
    final_ms = None
    arrivals = []

    def clock():
        return round((time.perf_counter() - start) * 1000)

    size, target = (HD_SIZE, HD_TARGET) if full_hd else (SIZE, TARGET)
    create = GatewayClient.continuous if live else GatewayClient
    client = create(loopback(gateway), token=os.getenv("OPENSKYDIVE_GATEWAY_TOKEN", ""))
    wire_size = None

    async def frame(*, pin: bool = False) -> int:
        nonlocal frames, wire_size
        # Use the same final pixels in every lane even if recognition is slow.
        tick = final_tick if pin else frames if requesting else min(frames, final_tick - 1)
        image = scene(tick if moving else 0, full_hd=full_hd)
        frames += 1
        seq, _, jpeg = await client.send_frame(image, screen_size=size)
        if pin:
            with Image.open(io.BytesIO(jpeg)) as wire:
                wire_size = list(wire.size)
        return seq

    async def video():
        while True:
            await asyncio.sleep(0.25 if moving else 1)
            await frame()

    async def progress():
        while True:
            event = await client.media_events.get()
            media.append((clock(), event))

    async def listener():
        # Start before playback. Reading only after a request hides early proposals.
        while True:
            event = await client.next_event()
            if event is None or event["type"] in {"error", "turn.failed", "turn.cancelled", "route.changed"}:
                raise RuntimeError("Policy failed to complete the proposal")
            arrivals.append((clock(), requesting, event))
            if event["type"] == "turn.completed":
                return

    async def recognize(ws):
        nonlocal final_ms
        while True:
            event = await ws.receive_json(timeout=12)
            kind = event.get("type")
            if kind == "partial":
                partials.append(clock())
            if kind == "final":
                final_ms = clock()
                return event["text"]
            if kind in {"error", "flushed", "unavailable"}:
                raise RuntimeError("ASR did not provide a complete instruction")

    async def cancel(task):
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    async with AsyncExitStack() as stack:
        stack.push_async_callback(client.close)
        await client.connect()
        created = await client.create_session(
            task="" if live else CLIP_TASK, profile="continuous" if live else "step",
            mode="realtime" if live else "step", audio=not stream,
        )
        if stream:
            session = await stack.enter_async_context(aiohttp.ClientSession())
            key = os.getenv("OPENSKYDIVE_ASR_TOKEN")
            ws = await stack.enter_async_context(session.ws_connect(
                gateway_stt_ws_url(loopback(asr)), headers={"Authorization": f"Bearer {key}"} if key else {},
            ))
            ready = await ws.receive_json(timeout=8)
            if ready.get("type") != "ready" or ready.get("sample_rate") != RATE:
                raise RuntimeError("Streaming ASR is unavailable or incompatible")
        start = time.perf_counter()
        events = asyncio.create_task(listener())
        stack.push_async_callback(cancel, events)
        if live:
            stack.push_async_callback(cancel, asyncio.create_task(progress()))
            await frame()
            feed = asyncio.create_task(video())
            stack.push_async_callback(cancel, feed)
        if stream:
            transcript = asyncio.create_task(recognize(ws))
            stack.push_async_callback(cancel, transcript)
        elif live and not deferred:
            await client.begin_speech(0)
        for i in range(0, len(pcm), CHUNK * 2):
            chunk = pcm[i:i + CHUNK * 2]
            await asyncio.sleep(max(0, start + (i + len(chunk)) / (2 * RATE) - time.perf_counter()))
            if stream:
                await ws.send_bytes(chunk)
            elif live and not deferred:
                await client.send_audio(chunk)
        end = clock()
        if stream:
            await ws.send_json({"type": "flush"})
            instruction = await transcript
            await client.set_goal(instruction)
        else:
            if deferred:
                await client.begin_speech(0)
                for i in range(0, len(pcm), 2 * RATE):
                    await client.send_audio(pcm[i:i + 2 * RATE])
            elif not live:
                await client.send_audio(pcm)
            await client.end_audio()
            if live:
                await client.set_goal("", spoken=True)
        pinned = await frame(pin=True)
        requested = clock()
        requesting = True
        turn_id = await client.request_turn(obs_seq=pinned, step=1, include_prev=False)
        await asyncio.wait_for(events, 25)
        proposals = []
        usage = {}
        early = mismatched = 0
        for stamp, after_request, event in arrivals:
            if event["type"] == "action":
                early += int(not after_request)
                mismatched += int(event.get("turn_id") != turn_id or event.get("session_id") != client.session_id
                                  or (live and event.get("revision") != client.goal_revision))
                proposals.append((stamp, action_norm1000_to_pixel(event["action"], *size)))
            if event["type"] == "usage":
                usage = {k: event[k] for k in ("input_tokens", "output_tokens")}
        if live:
            if feed.done():
                await feed
            await cancel(feed)
            await client.media_control("goal.clear")

    if any(event.get("failed") for _, event in media):
        raise RuntimeError("The media worker reported a failure")
    completed = [(ms, e) for ms, e in media if e["stage"] == "prefill" and e.get("samples")]
    consumed = sorted({e["samples"] for ms, e in completed if ms < end and e["samples"] < len(pcm) // 2})
    bound = next((e for _, e in media if e["stage"] == "bind"), {})
    proposal_ms, action = proposals[0] if proposals else (None, None)
    hit = bool(action and action.type == "click" and target[0] <= action.x <= target[2]
               and target[1] <= action.y <= target[3])
    marker = None
    if action and action.type == "annotate":
        # A correction can withdraw the click and request only a marker.
        # Retain its geometry for evaluation without saving generated text.
        marker = {key: value for key, value in action.to_dict().items()
                  if key in {"shape", "x", "y", "to_x", "to_y"}}
    consume_new_frame = [
        e["frame_seq"] for ms, e in media if requested < ms < (proposal_ms or requested)
        and e["stage"] in {"prefill", "vision"} and e.get("frame_seq", 0) > pinned
    ]
    return {
        "lane": lane, "moving": moving, "model_route": created["route"],
        "screen_size": list(size), "wire_size": wire_size, "target_xyxy": list(target),
        "audio_negotiated": created["capabilities"]["audio"], "frames_sent": frames,
        "replay_ms": end, "endpoint_to_request_ms": requested - end,
        "asr_partial_first_ms": partials[0] if partials else None,
        "asr_final_after_endpoint_ms": final_ms - end if final_ms is not None else None,
        "prefilled_sample_counts_before_endpoint": consumed,
        "audio_cache_before_endpoint": [
            [e["samples"], e.get("encoder_tokens_reused", 0), e.get("decoder_tokens_reused", 0)]
            for ms, e in completed if ms < end and e.get("encoder_tokens_reused")
        ],
        "frames_processed_before_endpoint": len({
            e["frame_seq"] for ms, e in media if ms < end and e["stage"] in {"prefill", "vision"}
            and e.get("frame_seq") and not e.get("failed")
        }),
        "reduced_frames_before_endpoint": len({
            e["frame_seq"] for ms, e in media if ms < end and e.get("reduced") and e.get("frame_seq")
        }),
        "bound_images": bound.get("images"), "bound_tokens": bound.get("tokens"),
        "bound_samples": bound.get("samples"), "prefix_reused": bound.get("reused"),
        "bound_cached_tokens": bound.get("cached_tokens"),
        "bound_encoder_tokens_reused": bound.get("encoder_tokens_reused", 0),
        "bound_decoder_tokens_reused": bound.get("decoder_tokens_reused", 0),
        "bound_visual_reused": bound.get("visual_reused"),
        "bound_speech_reused": bound.get("speech_reused"),
        "visual_reuse_count": sum(bool(e.get("visual_reused")) for _, e in completed),
        "speech_reuse_count": sum(bool(e.get("speech_reused")) for _, e in completed),
        "early_proposals": early, "mismatched_proposals": mismatched,
        "new_frames_processed_during_request": len(consume_new_frame),
        "proposal_after_endpoint_ms": proposal_ms - end if proposal_ms is not None else None,
        "proposal_count": len(proposals), "action": action.type if action else None,
        "marker": marker,
        "point": [action.x, action.y] if action and action.x is not None else None,
        "hit": hit, "usage": usage,
    }


def valid(record: dict, samples: int) -> bool:
    """Check transport and prefill evidence separately from the target hit rate."""
    if ("failed" in record or record["proposal_count"] != 1
            or record["early_proposals"] or record["mismatched_proposals"]):
        return False
    lane = record["lane"]
    if lane not in LANES or record["audio_negotiated"] is not (lane != "stream"):
        return False
    prefilled = record["prefilled_sample_counts_before_endpoint"]
    if any(type(n) is not int or not 0 < n < samples for n in prefilled):
        return False
    if lane == "clip":
        return not prefilled
    if lane == "stream":
        return (not prefilled and record["bound_samples"] in (None, 0)
                and record["frames_processed_before_endpoint"] > 0
                and record["asr_final_after_endpoint_ms"] is not None)
    return (record["bound_samples"] == samples and record["frames_processed_before_endpoint"] > 0
            and bool(prefilled) == (lane == "native"))


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gateway", default="http://127.0.0.1:17880", type=loopback)
    parser.add_argument("--asr", default="http://127.0.0.1:17881", type=loopback)
    parser.add_argument("--wav", type=Path, required=True)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--full-hd", action="store_true", help="Replay a 1920x1080 scene and report the transmitted size")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--lanes", nargs="+", choices=LANES, default=LANES)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    lanes = list(dict.fromkeys(args.lanes))
    pcm = load_pcm(args.wav, clip="clip" in lanes)
    records = []
    for index in range(args.repeat):
        for moving in (False, True):
            for lane in lanes:
                try:
                    result = await run_case(args.gateway, args.asr, pcm, lane, moving, full_hd=args.full_hd)
                except Exception as exc:
                    result = {"lane": lane, "moving": moving, "failed": type(exc).__name__}
                result["valid"] = valid(result, len(pcm) // 2)
                records.append(result)
                print(json.dumps(result, ensure_ascii=False), flush=True)
            lanes = lanes[1:] + lanes[:1]
    if args.out:
        args.out.write_text(json.dumps({
            "level": "E1", "audio_samples": len(pcm) // 2, "sample_rate": RATE, "chunk_samples": CHUNK,
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
            "pcm_sha256": hashlib.sha256(pcm).hexdigest(), "records": records,
        }, indent=2) + "\n", encoding="utf-8")
    if not all(record["valid"] for record in records):
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
