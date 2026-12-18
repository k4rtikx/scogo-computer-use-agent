"""Print a single point on a saved image using a local OpenSkydive grounding head."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from PIL import Image

from openskydive.providers.base import PlanContext
from openskydive.providers.grounding_head import GroundingHeadProvider


async def locate(provider: GroundingHeadProvider, path: Path, task: str) -> dict:
    """Use the original image size even when the model receives a smaller frame."""
    if not task.strip():
        raise ValueError("expected a target description")
    with Image.open(path) as source:
        image = source.convert("RGB")
    ctx = PlanContext(task=task, screen=image, screen_size=image.size, step=1)
    action = (await provider.plan(ctx)).action
    if action.x is None or action.y is None or not (0 <= action.x < image.width and 0 <= action.y < image.height):
        raise ValueError("invalid grounding point")
    return {"x": action.x, "y": action.y, "screen_size": list(image.size)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Local Qwen2.5-Omni-3B directory")
    parser.add_argument("--head", type=Path, required=True, help="Path to the grounding head checkpoint")
    parser.add_argument("--image", type=Path, required=True, help="Screenshot on disk")
    parser.add_argument("--task", required=True, help="Description of the requested target")
    args = parser.parse_args(argv)
    if not (args.model / "config.json").is_file():
        parser.error("--model must point to a local model directory with config.json")
    if not args.head.is_file() or not args.image.is_file():
        parser.error("--head and --image must point to local files")
    if not args.task.strip():
        parser.error("--task must contain a target description")
    provider = GroundingHeadProvider(model_path=str(args.model.resolve()), head_path=str(args.head.resolve()))
    result = asyncio.run(locate(provider, args.image, args.task))
    print(json.dumps(result, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
