"""Guard the offline continuous replay's measurement and input boundaries."""

import argparse
import wave

import pytest

from benchmarks.continuous_smoke import HD_SIZE, HD_TARGET, RATE, SIZE, TARGET, load_pcm, loopback, scene, valid


@pytest.mark.parametrize("size,target,hd", [(SIZE, TARGET, False), (HD_SIZE, HD_TARGET, True)])
def test_motion_changes_only_the_ticker_at_each_resolution(size, target, hd):
    from PIL import ImageChops

    still, moved = scene(0, full_hd=hd), scene(4, full_hd=hd)
    assert still.size == moved.size == size
    x, y, right, bottom = target
    assert still.getpixel(((x + right) // 2, (y + bottom) // 2)) == (0, 0, 255)
    assert ImageChops.difference(still, moved).getbbox()[3] < y


def record(lane, **changes):
    return {
        "lane": lane, "proposal_count": 1, "early_proposals": 0, "mismatched_proposals": 0,
        "audio_negotiated": lane != "stream",
        "prefilled_sample_counts_before_endpoint": [8000, 16000] if lane == "native" else [],
        "bound_samples": 0 if lane == "stream" else 32000,
        "frames_processed_before_endpoint": 0 if lane == "clip" else 1,
        "asr_final_after_endpoint_ms": 10 if lane == "stream" else None, "hit": False,
        **changes,
    }


@pytest.mark.parametrize("lane", ["native", "stream", "clip", "deferred"])
def test_proposal_correctness_and_transport_are_independent(lane):
    assert valid(record(lane), 32000)
    for field, value in (("proposal_count", 2), ("early_proposals", 1), ("mismatched_proposals", 1),
                         ("audio_negotiated", lane == "stream")):
        assert not valid(record(lane, hit=True, **{field: value}), 32000)
    assert not valid({"failed": "TimeoutError"}, 32000)


def test_progress_requires_real_work_for_the_selected_lane():
    for prefix in ([], [0], [True], [32000], [40000]):
        assert not valid(record("native", prefilled_sample_counts_before_endpoint=prefix), 32000)
    for lane in ("deferred", "clip", "stream"):
        assert not valid(record(lane, prefilled_sample_counts_before_endpoint=[8000]), 32000)
    for lane in ("native", "deferred", "stream"):
        assert not valid(record(lane, frames_processed_before_endpoint=0), 32000)
        assert not valid(record(lane, bound_samples=8000), 32000)
    assert not valid(record("stream", asr_final_after_endpoint_ms=None), 32000)


def test_replay_only_accepts_local_endpoints():
    for address in ("localhost:17880", "http://127.0.0.1:17880", "ws://[::1]:17880"):
        assert loopback(address) == address
    for address in ("https://example.org", "http://127.0.0.1@example.org", "ws://a@localhost",
                    "ws://localhost?key=unsafe", "http://localhost#unsafe"):
        with pytest.raises(argparse.ArgumentTypeError):
            loopback(address)


def test_replay_validates_pcm_before_opening_connections(tmp_path):
    path = tmp_path / "input.wav"

    def write(seconds, *, rate=RATE, level=1):
        with wave.open(str(path), "wb") as wav:
            wav.setparams((1, 2, rate, 0, "NONE", ""))
            wav.writeframes(bytes((level, 0)) * int(seconds * rate))

    write(1)
    assert len(load_pcm(path)) == RATE * 2
    write(7)
    assert len(load_pcm(path, clip=False)) == RATE * 14
    with pytest.raises(ValueError):
        load_pcm(path)
    for options in ({"seconds": 0.5}, {"seconds": 1, "rate": 8000}, {"seconds": 1, "level": 0},
                    {"seconds": 16}):
        write(**options)
        with pytest.raises(ValueError):
            load_pcm(path, clip=False)
