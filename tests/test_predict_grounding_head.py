"""Offline tests for the single-screenshot grounding command."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest
from PIL import Image

from training.predict_grounding_head import GroundingHeadProvider, locate, main


def _args(tmp_path):
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    head = tmp_path / "head.pt"
    head.touch()
    image = tmp_path / "panel.png"
    Image.new("L", (1920, 1080)).save(image)
    return [
        "--model", str(tmp_path),
        "--head", str(head),
        "--image", str(image),
        "--task", "打开筛选菜单",
    ]


@pytest.mark.parametrize(("nx", "ny", "point"), [(0.25, 0.5, (480, 540)), (1.0, 0.0, (1919, 0))])
def test_predict_uses_original_image_size(tmp_path, monkeypatch, capsys, nx, ny, point):
    def locate_normalized(self, ctx):
        assert ctx.screen.mode == "RGB"
        assert ctx.screen_size == ctx.screen.size == (1920, 1080)
        assert ctx.task == "打开筛选菜单"
        assert self.image_max_pixels is None  # Read it from the checkpoint at load time.
        return nx, ny, (960, 540)

    monkeypatch.setattr(GroundingHeadProvider, "locate", locate_normalized)
    assert main(_args(tmp_path)) == 0
    result = json.loads(capsys.readouterr().out)
    assert result == {"x": point[0], "y": point[1], "screen_size": [1920, 1080]}


@pytest.mark.parametrize("flag", ["--model", "--head", "--image", "--task"])
def test_predict_checks_local_inputs_before_loading(tmp_path, flag):
    args = _args(tmp_path)
    args[args.index(flag) + 1] = "  " if flag == "--task" else str(tmp_path / "missing")
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 2


@pytest.mark.parametrize("x", [None, -1, 1920])
def test_predict_does_not_emit_invalid_points(tmp_path, x):
    class InvalidProvider:
        async def plan(self, ctx):
            return SimpleNamespace(action=SimpleNamespace(x=x, y=0))

    _args(tmp_path)
    with pytest.raises(ValueError, match="invalid grounding point"):
        asyncio.run(locate(InvalidProvider(), tmp_path / "panel.png", "OK"))
