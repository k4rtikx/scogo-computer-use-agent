"""Synthetic frame tests. Never initialize a desktop or open a capture device."""

import sys
from types import SimpleNamespace

import pytest

from openskydive.backends import real


def decode_fake_shot(monkeypatch, shot):
    monkeypatch.setitem(sys.modules, "mss", SimpleNamespace())
    monkeypatch.setattr(real.ImageGrab, "grab", lambda: pytest.fail("unexpected desktop capture"))
    capture = SimpleNamespace(monitors=[{}], grab=lambda monitor: shot)
    runtime = real.RealRuntime.__new__(real.RealRuntime)
    runtime._thread_local = SimpleNamespace(mss=capture)
    return runtime._capture_windows()


def test_bgrx_decode_ignores_alpha_and_preserves_row_order(monkeypatch):
    shot = SimpleNamespace(
        size=(2, 2),
        bgra=bytes([3, 2, 1, 0, 6, 5, 4, 255, 9, 8, 7, 128, 12, 11, 10, 77]),
    )
    frame = decode_fake_shot(monkeypatch, shot)
    assert (frame.mode, frame.size) == ("RGB", (2, 2))
    assert frame.tobytes() == bytes(range(1, 13))


def test_rgb_only_shot(monkeypatch):
    shot = SimpleNamespace(size=(2, 1), rgb=bytes([1, 2, 3, 4, 5, 6]))
    assert decode_fake_shot(monkeypatch, shot).tobytes() == shot.rgb
