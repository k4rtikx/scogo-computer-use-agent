"""Add ``thinker.`` prefix to exported Qwen2.5-Omni Thinker safetensors for vLLM compatibility.

vLLM's ``Qwen2_5OmniThinkerForConditionalGeneration.hf_to_vllm_mapper`` expects
keys prefixed with ``thinker.`` (``thinker.lm_head.*``, ``thinker.model.*``,
``thinker.visual.*``, ``thinker.audio_tower.*``), whereas HF
``Qwen2_5OmniThinkerForConditionalGeneration.save_pretrained()`` writes bare
keys (``lm_head.*``, ``model.*``, ``visual.*``, ``audio_tower.*``).

This script rewrites only the JSON header of ``*.safetensors`` (plus any
``model.safetensors.index.json``) in-place or into a target directory without
touching tensor bytes, so it is bit-exact and takes only a few seconds.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
from pathlib import Path

_BARE_PREFIXES = ("lm_head.", "model.", "visual.", "audio_tower.")


def _needs_prefix(key: str) -> bool:
    return key.startswith(_BARE_PREFIXES) and not key.startswith("thinker.")


def _rewrite_safetensors(src: Path, dst: Path) -> int:
    with src.open("rb") as f:
        header_len_bytes = f.read(8)
        if len(header_len_bytes) != 8:
            raise ValueError(f"Invalid safetensors file: {src}")
        (header_len,) = struct.unpack("<Q", header_len_bytes)
        header = json.loads(f.read(header_len).decode("utf-8"))

        renamed = 0
        new_header: dict = {}
        for k, v in header.items():
            if k == "__metadata__":
                new_header[k] = v
            elif _needs_prefix(k):
                new_header["thinker." + k] = v
                renamed += 1
            else:
                new_header[k] = v

        if renamed == 0 and src.resolve() == dst.resolve():
            return 0

        new_header_bytes = json.dumps(new_header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        tmp = dst.with_suffix(dst.suffix + ".tmp")
        with tmp.open("wb") as out:
            out.write(struct.pack("<Q", len(new_header_bytes)))
            out.write(new_header_bytes)
            shutil.copyfileobj(f, out, length=16 * 1024 * 1024)
    os.replace(tmp, dst)
    return renamed


def fix_directory(model_dir: Path) -> dict[str, int]:
    stats: dict[str, int] = {}
    for st in sorted(model_dir.glob("*.safetensors")):
        stats[st.name] = _rewrite_safetensors(st, st)
    idx_path = model_dir / "model.safetensors.index.json"
    if idx_path.exists():
        idx = json.loads(idx_path.read_text(encoding="utf-8"))
        wm = idx.get("weight_map")
        if isinstance(wm, dict):
            changed = 0
            new_wm = {}
            for k, v in wm.items():
                if _needs_prefix(k):
                    new_wm["thinker." + k] = v
                    changed += 1
                else:
                    new_wm[k] = v
            if changed:
                idx["weight_map"] = new_wm
                idx_path.write_text(json.dumps(idx, indent=2, ensure_ascii=False), encoding="utf-8")
                stats[idx_path.name] = changed
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path, help="Exported thinker model directory")
    args = parser.parse_args()
    stats = fix_directory(args.model_dir)
    print(json.dumps({"model_dir": str(args.model_dir), "renamed": stats}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
