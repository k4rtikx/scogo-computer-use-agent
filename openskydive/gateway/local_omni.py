"""Stateful local quantized Qwen2.5-Omni Thinker + LoRA adapter for openskydive.gateway.v1.

Runs a 4-bit NF4 quantized (or bf16 merged) ``Qwen/Qwen2.5-Omni-3B`` (or 7B)
Thinker directly on a local consumer GPU (e.g. RTX 4070 12 GB, ~3.6 GB peak
VRAM in 4-bit) with a trained OpenSkydive LoRA adapter:

* ``rui232/openskydive-omni-3b-lora-v2`` (JSON output, default)
* ``rui232/openskydive-omni-3b-compact-lora`` (Compact DSL output, ``compact=True``)
* ``v4-1080`` exports (merged Compact policy, one current frame, prefix KV)

Key inference-layer capabilities:
* **Shared System Prefix KV Cache**: System prompt KV is prefilled once at load
  time and cloned into each session in <1 ms.
* **Stateful Session KV Cache (``kv_mode="stateful"``)**: Each ``session_id``
  maintains a live 3D M-RoPE ``DynamicCache`` across turns, incrementally
  appending only the new screenshot + step outcome delta (~350 tok) instead of
  re-prefilling the full conversation. Automatically rebases from the pinned
  system prefix when exceeding ``max_kv_turns`` or ``max_kv_tokens`` so VRAM
  stays strictly O(1).
* **In-memory Vision Feature LRU Cache**: Encodes each unique frame once (by
  SHA-256) and inserts its features into the image token slots on every turn.
* **Sub-50 ms Mid-Generation Cancellation + Transactional KV Rollback**:
  ``session.cancel(turn_id)`` sets a per-turn ``threading.Event`` checked on
  every decoded token, aborting immediately and cropping ``DynamicCache`` back
  to the pre-turn length so the session KV stays clean.
* **Incremental Line Streaming**: Multi-action Compact DSL turns emit each
  completed action line to the Gateway as soon as its newline finishes.

Heavy ML dependencies (``torch``, ``transformers``, ``peft``, ``bitsandbytes``)
are imported lazily so base OpenSkydive installs remain lightweight.
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict, deque
from dataclasses import dataclass, field
import hashlib
import io
import logging
import os
from pathlib import Path
import re
import sys
import threading
import time
from types import EllipsisType
from typing import Any, AsyncIterator, Callable

from PIL import Image

from ..actions import ActionError, ParsedPlan, parse_plans
from ..compact import SYSTEM_PROMPT_COMPACT, parse_compact_commands
from ..control_hints import control_context
from ..omni_export import COMPACT_V2_ADAPTER, V4_MAX_PIXELS, V4_OMNI_ADAPTER, V4_PRESET, export_metadata
from ..omni_images import configure_image_pixels
from ..protocol import (
    COORDINATE_SPACE,
    INVALID_ACTION,
    MODEL_UNAVAILABLE,
    STALE_OBSERVATION,
    TERMINAL_ACTION_TYPES,
    FramePacket,
    ProtocolError,
    action_pixel_to_norm1000,
)
from .adapters import (
    AdapterCapabilities,
    AdapterEvent,
    AdapterSession,
    InferenceAdapter,
    SessionConfig,
    TurnRequest,
)
from .omni_decode import DecodeGraph
from .omni_live import LiveOmniInput, MediaPrefix
from .visual_session import (
    frame_identity_stale,
    observation_identity_valid,
    scene_changed_packets,
)
from .omni_speech import SpeechFeatures, encode_speech, window_frames

logger = logging.getLogger("openskydive.gateway.local_omni")

DEFAULT_OMNI_BASE_MODEL = "Qwen/Qwen2.5-Omni-3B"
DEFAULT_OMNI_ADAPTER = "rui232/openskydive-omni-3b-lora-v2"
V4_FULL_CLEAN_ADAPTER = "rui232/openskydive-omni-3b-v4-1080-full-clean-lora"
VALID_KV_MODES = ("auto", "stateful", "prefix", "stateless")


def _is_v4_adapter(adapter_id: str | None) -> bool:
    """Recognize an explicitly selected LoRA, including the full-clean Hub layout."""
    path = Path((adapter_id or "").strip())
    if path.name == Path(V4_OMNI_ADAPTER).name:
        return True
    if path.name in {"final", "epoch_1"}:
        path = path.parent
    elif path.parent.name == "checkpoints" and re.fullmatch(r"checkpoint-[0-9]+", path.name):
        path = path.parent.parent
    return path.name == Path(V4_FULL_CLEAN_ADAPTER).name


def resolve_local_omni_path(repo_or_path: str) -> str:
    """Prefer a pre-downloaded local cache under training/cache/<name> when present."""
    if not repo_or_path or Path(repo_or_path).exists():
        return repo_or_path
    repo_root = Path(__file__).resolve().parent.parent.parent
    short_name = repo_or_path.rsplit("/", 1)[-1]
    candidate = repo_root / "training" / "cache" / short_name
    if (candidate / "config.json").exists() or (candidate / "adapter_config.json").exists():
        return str(candidate)
    return repo_or_path


def _remap_omni_lora_state_dict(
    state_dict: dict[str, Any],
    expected_keys: set[str],
) -> tuple[dict[str, Any], int]:
    """Remap Qwen2.5-Omni Thinker LoRA keys across transformers 4.x/5.x module layouts.

    Some transformers versions nest Thinker submodules under
    ``model.{audio_tower,visual,language_model}`` while others place them at
    ``{audio_tower,visual,model}``. Remapping keeps trained adapters portable
    across versions without re-saving weights.
    """
    if not state_dict or not expected_keys:
        return state_dict, 0
    if any(k in expected_keys for k in state_dict):
        return state_dict, 0

    forward_map = (
        ("base_model.model.model.audio_tower.", "base_model.model.audio_tower."),
        ("base_model.model.model.visual.", "base_model.model.visual."),
        ("base_model.model.model.language_model.", "base_model.model.model."),
    )
    reverse_map = tuple((dst, src) for src, dst in forward_map)

    for mapping in (forward_map, reverse_map):
        candidate: dict[str, Any] = {}
        remapped_count = 0
        for k, v in state_dict.items():
            new_k = k
            for old_prefix, new_prefix in mapping:
                if k.startswith(old_prefix):
                    new_k = new_prefix + k[len(old_prefix) :]
                    remapped_count += 1
                    break
            candidate[new_k] = v
        if remapped_count and any(k in expected_keys for k in candidate):
            return candidate, remapped_count

    return state_dict, 0


def _apply_hybrid_swa(config: Any, window: int, global_every: int = 6) -> dict[str, Any]:
    """Configure hybrid sliding-window attention on a Qwen2.5-Omni thinker config."""
    if not window or int(window) <= 0:
        return {}
    text_cfg = getattr(config, "text_config", config)
    layers = getattr(text_cfg, "layer_types", None)
    n_layers = int(getattr(text_cfg, "num_hidden_layers", 0) or (len(layers) if layers else 0))
    if n_layers <= 0:
        return {}
    step = max(1, int(global_every) + 1)
    layer_types = ["full_attention" if i % step == 0 else "sliding_attention" for i in range(n_layers)]
    text_cfg.layer_types = layer_types
    text_cfg.sliding_window = int(window)
    text_cfg.use_sliding_window = True
    return {
        "window": int(window),
        "swa_global_every": int(global_every),
        "layers": n_layers,
        "sliding_layers": layer_types.count("sliding_attention"),
        "global_layers": layer_types.count("full_attention"),
    }


def _load_peft_adapter(model: Any, adapter_id: str, *, strict: bool = False) -> Any:
    """Load a PEFT LoRA adapter with automatic Qwen2.5-Omni key-layout alignment."""
    from .lora import load_checked_lora

    adapter_dir = Path(adapter_id)
    weights_path: Path | None = None
    filenames = ("adapter_model.safetensors",) if strict else ("adapter_model.safetensors", "adapter_model.bin")
    if adapter_dir.is_dir():
        for fname in filenames:
            cand = adapter_dir / fname
            if cand.exists():
                weights_path = cand
                break
    else:
        try:
            from huggingface_hub import hf_hub_download

            for fname in filenames:
                try:
                    weights_path = Path(hf_hub_download(repo_id=adapter_id, filename=fname))
                    break
                except Exception:  # noqa: BLE001
                    continue
        except Exception:  # noqa: BLE001
            weights_path = None

    if strict and (weights_path is None or weights_path.suffix != ".safetensors"):
        raise ValueError("The v4 adapter requires safetensors")
    if weights_path is None:
        raise ValueError("Cannot load the requested Omni LoRA weights")
    return load_checked_lora(model, adapter_id, weights_path, align=_remap_omni_lora_state_dict)


def _merge_decoder(model: Any, torch: Any) -> None:
    """Fold LoRA only into unquantized language layers. Keep both NF4 towers intact."""
    from peft.tuners.lora import LoraLayer

    base = model.get_base_model().model
    language = getattr(base, "language_model", base)
    count = 0
    for name, layer in list(language.layers.named_modules()):
        if isinstance(layer, LoraLayer):
            weight = layer.get_base_layer()
            if type(weight) is not torch.nn.Linear:
                raise ValueError("The requested full precision decoder was quantized")
            layer.merge()
            language.layers.set_submodule(name, weight)
            count += 1
    if not count:
        raise ValueError("No language adapters found for the requested decoder")
    logger.info("Merged %d language projections. Vision and speech keep their NF4 weights.", count)


def _clone_dynamic_cache(cache: Any) -> Any:
    """Deep-clone a transformers DynamicCache (supports transformers 4.x and 5.x)."""
    from transformers.cache_utils import DynamicCache

    new_cache = DynamicCache()
    layers = getattr(cache, "layers", None)
    if layers is not None:
        for idx, layer in enumerate(layers):
            keys = getattr(layer, "keys", None)
            values = getattr(layer, "values", None)
            if keys is not None and values is not None:
                new_cache.update(keys.clone(), values.clone(), idx)
        return new_cache

    # Fallback for older transformers 4.x DynamicCache (`key_cache` / `value_cache`).
    key_cache = getattr(cache, "key_cache", None)
    value_cache = getattr(cache, "value_cache", None)
    if key_cache is not None and value_cache is not None:
        for idx, (k, v) in enumerate(zip(key_cache, value_cache)):
            if k is not None and v is not None:
                new_cache.update(k.clone(), v.clone(), idx)
    return new_cache


def _rollback_dynamic_cache(cache: Any, target_len: int) -> None:
    """Rollback a DynamicCache in-place to ``target_len`` tokens (supports 4.x & 5.x)."""
    if cache is None:
        return
    cur_len = int(cache.get_seq_length())
    to_remove = cur_len - int(target_len)
    if to_remove <= 0:
        return
    layers = getattr(cache, "layers", None)
    if layers is not None:
        # transformers 5.x DynamicCache.crop expects a negative delta (-tokens_to_remove).
        cache.crop(-to_remove)
    else:
        # transformers 4.x DynamicCache.crop expects the absolute target length.
        cache.crop(int(target_len))


def _is_balanced_json_object(text: str) -> bool:
    """Return True once ``text`` contains a complete balanced top-level JSON object."""
    start = text.find("{")
    if start < 0:
        return False
    depth = 0
    in_str = False
    escape = False
    for ch in text[start:]:
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return True
    return False


# Matches training/omni_common.py SYSTEM_PROMPT so LoRA weights fire cleanly.
LOCAL_OMNI_JSON_SYSTEM_PROMPT = """You are OpenSkydive, a real-time computer-use agent controlling a desktop.
You see the current desktop screenshot (and sometimes the previous screenshot for temporal context). You may also receive the user's instruction as a spoken audio clip instead of text.
Reply with exactly ONE JSON object and nothing else:
{"thought": "<short reasoning>", "message": "<optional user update>", "action": {...}}
Optional batched form when the next two steps are deterministic:
{"thought": "<short reasoning>", "message": "", "actions": [{...}, {...}]}

Action objects (pixel coordinates, origin top-left):
- {"type":"click","x":int,"y":int,"label":"<what you click>"}
- {"type":"double_click","x":int,"y":int,"label":"..."}
- {"type":"right_click","x":int,"y":int,"label":"..."}
- {"type":"move","x":int,"y":int}
- {"type":"drag","x":int,"y":int,"to_x":int,"to_y":int}
- {"type":"scroll","x":int,"y":int,"amount":int}
- {"type":"type","text":"..."}
- {"type":"key","keys":"ctrl+s"}
- {"type":"wait","duration_ms":int}
- {"type":"annotate","shape":"circle|arrow|rect|highlight|text","x":int,"y":int,"to_x":int,"to_y":int,"text":"..."}
- {"type":"ask","text":"..."}
- {"type":"done","text":"..."}

Rules:
- Reply with ONE JSON object per step (or the optional batched form when asked).
- Always include a descriptive label on clicks.
- Use screen pixel coordinates matching the screenshot's resolution (stated in the user message).
- Reply with JSON only — no markdown fences, no extra text."""


class TurnCancelledError(Exception):
    """Raised inside synchronous GPU generation when a turn is cancelled mid-decode."""


@dataclass
class _SessionKVState:
    """Per-session stateful KV cache, 3D M-RoPE position cursor, and ViT feature LRU."""

    kv: Any = None
    pos_cursor: int = 0
    turns_in_kv: int = 0
    rebase_count: int = 0
    # SHA-256(jpeg_bytes) -> (pooler_tensor, image_grid_thw_tensor)
    vision_cache: OrderedDict[str, tuple[Any, Any]] = field(default_factory=OrderedDict)
    max_vision_entries: int = 6
    live: LiveOmniInput | None = None

    def cache_vision(self, key: str, pooler_tensor: Any, grid_thw: Any) -> None:
        self.vision_cache[key] = (pooler_tensor, grid_thw)
        self.vision_cache.move_to_end(key)
        while len(self.vision_cache) > self.max_vision_entries:
            self.vision_cache.popitem(last=False)

    def get_vision(self, key: str) -> tuple[Any, Any] | None:
        hit = self.vision_cache.get(key)
        if hit is not None:
            self.vision_cache.move_to_end(key)
        return hit

    def reset_kv(self) -> None:
        self.kv = None
        self.pos_cursor = 0
        self.turns_in_kv = 0

    def release(self) -> None:
        self.kv = None
        self.pos_cursor = 0
        self.turns_in_kv = 0
        self.vision_cache.clear()


class _LocalOmniRuntime:
    """Thread-safe GPU runtime with shared system-prefix KV and stateful multi-turn decoding."""

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_OMNI_BASE_MODEL,
        adapter_id: str | None = DEFAULT_OMNI_ADAPTER,
        load_in_4bit: bool = True,
        dtype_name: str = "bf16",
        device: str = "cuda",
        image_max_pixels: int = 262144,
        max_new_tokens: int = 160,
        compact: bool = False,
        kv_mode: str = "auto",
        max_kv_turns: int = 4,
        max_kv_tokens: int = 4096,
        swa_window: int = 0,
        swa_global_every: int = 6,
        wide_decoder: bool = False,
    ) -> None:
        self.model_id = resolve_local_omni_path(model_id)
        cleaned_adapter = (adapter_id or "").strip()
        self.strict_adapter = _is_v4_adapter(cleaned_adapter)
        self.adapter_id = resolve_local_omni_path(cleaned_adapter) if cleaned_adapter else None
        self.load_in_4bit = bool(load_in_4bit)
        self.wide_decoder = wide_decoder
        self._decode_graph: DecodeGraph | None = None
        self._audio_window = 0
        self.dtype_name = dtype_name
        self.device_name = device
        self.image_max_pixels = int(image_max_pixels)
        self.max_new_tokens = int(max_new_tokens)
        self.compact = bool(compact)
        req_kv_mode = kv_mode if kv_mode in VALID_KV_MODES else "auto"
        # Compact DSL & streaming adapters generalize cleanly across multi-turn incremental KV;
        # single-turn JSON v2 LoRA preserves exact prompt parity via System Prefix KV + ViT Cache.
        if req_kv_mode == "auto":
            self.kv_mode = "stateful" if self.compact else "prefix"
        else:
            self.kv_mode = req_kv_mode
        self.max_kv_turns = max(1, int(max_kv_turns))
        self.max_kv_tokens = max(1024, int(max_kv_tokens))
        self.swa_window = max(0, int(swa_window))
        self.swa_global_every = max(1, int(swa_global_every))

        self._lock = threading.Lock()
        self._loaded = False
        self._processor: Any = None
        self._model: Any = None
        self._base_model: Any = None
        self._prefix_language: Any = None
        self._torch: Any = None
        self._dtype: Any = None
        self._device: Any = None
        self._system_prefix_kv: Any = None
        self._system_prefix_len: int = 0
        self._stop_ids: set[int] = set()
        self._close_turn_ids: Any = None
        self._image_token: str = "<|IMAGE|>"
        self._audio_token: str = "<|AUDIO|>"

    @property
    def system_prompt(self) -> str:
        return SYSTEM_PROMPT_COMPACT if self.compact else LOCAL_OMNI_JSON_SYSTEM_PROMPT

    def ensure_loaded(self) -> None:
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            if sys.platform == "win32":
                os.environ.setdefault("USE_HUB_KERNELS", "NO")
                os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
            try:
                import torch
                from transformers import (
                    BitsAndBytesConfig,
                    Qwen2_5OmniProcessor,
                    Qwen2_5OmniThinkerConfig,
                    Qwen2_5OmniThinkerForConditionalGeneration,
                )
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(
                    "Local Omni inference requires torch, transformers (with Qwen2.5-Omni), "
                    f"peft, accelerate, and bitsandbytes: {exc}"
                ) from exc

            t0 = time.perf_counter()
            logger.info(
                "Loading local Qwen2.5-Omni thinker (%s, adapter=%s, 4bit=%s, kv_mode=%s, max_pixels=%d)...",
                self.model_id,
                self.adapter_id or "none",
                self.load_in_4bit,
                self.kv_mode,
                self.image_max_pixels,
            )

            use_cuda = self.device_name.startswith("cuda") and torch.cuda.is_available()
            if self.dtype_name == "bf16" and (not use_cuda or not torch.cuda.is_bf16_supported()):
                dtype = torch.float16 if use_cuda else torch.float32
            else:
                dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}.get(
                    self.dtype_name, torch.bfloat16
                )

            processor = Qwen2_5OmniProcessor.from_pretrained(self.model_id)
            configure_image_pixels(processor, self.image_max_pixels)

            model_config = None
            if self.swa_window > 0:
                model_config = Qwen2_5OmniThinkerConfig.from_pretrained(self.model_id)
                swa_info = _apply_hybrid_swa(model_config, self.swa_window, self.swa_global_every)
                logger.info("Applied hybrid SWA config: %s", swa_info)

            if self.load_in_4bit and use_cuda:
                quant_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=dtype,
                    llm_int8_skip_modules=["model.layers", "language_model.layers", "lm_head"] if self.wide_decoder else None,
                )
                model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
                    self.model_id,
                    config=model_config,
                    quantization_config=quant_config,
                    dtype=dtype,
                    attn_implementation="sdpa",
                    device_map={"": 0},
                    low_cpu_mem_usage=True,
                )
            else:
                model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
                    self.model_id,
                    config=model_config,
                    dtype=dtype,
                    attn_implementation="sdpa",
                    device_map={"": 0} if use_cuda and self.wide_decoder else None,
                    low_cpu_mem_usage=True,
                )

            if self.adapter_id:
                model = _load_peft_adapter(model, self.adapter_id, strict=self.strict_adapter)
                if self.wide_decoder and self.load_in_4bit and use_cuda:
                    _merge_decoder(model, torch)
                # Merge the BF16/FP16 stack once to avoid per-token PEFT overhead.
                # In 4-bit NF4, keep LoRA unmerged to avoid 4-bit re-quantization coordinate rounding error.
                if not self.load_in_4bit and hasattr(model, "merge_and_unload"):
                    model = model.merge_and_unload()
                    logger.info("Merged LoRA weights into bf16 base model (zero runtime LoRA overhead)")

            if self.load_in_4bit and use_cuda:
                device = next(model.parameters()).device
            else:
                device = torch.device("cuda" if use_cuda else "cpu")
                model.to(device)
            model.eval()

            self._torch = torch
            self._processor = processor
            self._model = model
            self._base_model = model if hasattr(model, "get_rope_index") else model.get_base_model()
            thinker = model.get_base_model() if hasattr(model, "get_base_model") else model
            language = getattr(thinker, "model", None)
            if type(language).__name__ == "Qwen2_5OmniThinkerTextModel":
                self._prefix_language = language
            self._dtype = dtype
            self._device = device
            if self.kv_mode == "prefix" and not self.swa_window:
                self._audio_window = window_frames(self._base_model, torch)
                if self.wide_decoder and use_cuda:
                    from .omni_vision import batch_windows

                    if batch_windows(torch, thinker):
                        logger.info("Checking batched local attention on the first frame of each layout")
            self._image_token = str(getattr(processor, "image_token", "<|IMAGE|>"))
            self._audio_token = str(getattr(processor, "audio_token", "<|AUDIO|>"))

            tok = processor.tokenizer
            eos_id = getattr(tok, "eos_token_id", None)
            im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
            self._stop_ids = {int(x) for x in (eos_id, im_end_id) if isinstance(x, int) and x >= 0}
            self._close_turn_ids = tok("<|im_end|>\n", return_tensors="pt", add_special_tokens=False)[
                "input_ids"
            ].to(device)

            if self.kv_mode in {"stateful", "prefix"}:
                self._precompute_system_prefix_kv()
                if self.wide_decoder and use_cuda and not self.swa_window:
                    self._prepare_decode_graph()

            self._loaded = True

            elapsed = time.perf_counter() - t0
            vram_gb = (torch.cuda.memory_allocated() / (1024**3)) if use_cuda else 0.0
            logger.info(
                "Local Omni ready in %.1fs (kv_mode=%s, sys_prefix=%d tok, VRAM allocated: %.2f GB)",
                elapsed,
                self.kv_mode,
                self._system_prefix_len,
                vram_gb,
            )

    def _prepare_decode_graph(self) -> None:
        torch = self._torch
        try:
            with torch.no_grad():
                base = self._model.get_base_model() if hasattr(self._model, "get_base_model") else self._model
                slots = 4096 if self.image_max_pixels >= 1920 * 1080 else 2048
                graph = DecodeGraph(torch, base, self._system_prefix_kv, capacity=slots)
                graph.verify(torch, self._model, _clone_dynamic_cache(self._system_prefix_kv),
                             self._close_turn_ids[:, :1])
                self._decode_graph = graph
                logger.info("Verified the live CUDA decoder (%d slots)", graph.capacity)
        except Exception as exc:
            logger.warning("CUDA graph unavailable (%s). Using eager decode with the same weights.", exc)

    def _precompute_system_prefix_kv(self) -> None:
        """Prefill the immutable system prompt once and cache its KV tensors on GPU."""
        from transformers.cache_utils import DynamicCache

        torch = self._torch
        tok = self._processor.tokenizer
        sys_text = f"<|im_start|>system\n{self.system_prompt}<|im_end|>\n"
        sys_ids = tok(sys_text, return_tensors="pt", add_special_tokens=False)["input_ids"].to(self._device)
        sys_len = int(sys_ids.shape[1])
        sys_pos = torch.arange(sys_len, device=self._device, dtype=torch.long).view(1, 1, -1).expand(3, 1, -1)
        sys_kv = DynamicCache()
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = self._model(
                input_ids=sys_ids,
                position_ids=sys_pos,
                past_key_values=sys_kv,
                use_cache=True,
            )
        self._system_prefix_kv = sys_kv
        self._system_prefix_len = sys_len
        logger.info("Prefilled shared system prefix KV (%d tok in %.0f ms)", sys_len, (time.perf_counter() - t0) * 1000.0)

    def _to_device(self, enc: dict[str, Any]) -> dict[str, Any]:
        torch = self._torch
        out: dict[str, Any] = {}
        for k, v in enc.items():
            if not torch.is_tensor(v):
                continue
            out[k] = v.to(device=self._device, dtype=self._dtype) if v.is_floating_point() else v.to(device=self._device)
        return out

    def _prepare_multimodal(
        self,
        text: str,
        image_bytes: list[bytes],
        audio_list: list[Any] | None,
        session: _SessionKVState | None,
    ) -> tuple[dict[str, Any], int]:
        """Keep the processor's image grid, and inject each frame at its own tokens.

        Some Thinker versions silently ignore an extra mm_encoder_outputs kwarg.
        They only replace the image placeholders when pixel_values is supplied.
        Use the same masked scatter as a normal forward on cache hits and misses.
        Older backbones without these APIs receive their ordinary pixels.
        """
        images = [Image.open(io.BytesIO(raw)).convert("RGB") for raw in image_bytes]
        kwargs: dict[str, Any] = {"text": [text], "images": images, "return_tensors": "pt"}
        if audio_list is not None:
            kwargs["audio"] = audio_list
        enc = self._processor(**kwargs)
        base = self._base_model
        # The multimodal module moved inside the generation wrapper in newer
        # Transformers. Keep the cached path available on both layouts.
        if not callable(getattr(base, "get_placeholder_mask", None)):
            base = getattr(base, "model", base)
        pixels, grid = enc.get("pixel_values"), enc.get("image_grid_thw")
        if image_bytes and (pixels is None or grid is None):
            raise ValueError("Omni processor omitted image pixels or grid")
        if (
            session is None or not image_bytes or pixels.ndim != 2
            or not all(callable(getattr(base, key, None)) for key in (
                "get_input_embeddings", "get_placeholder_mask", "get_image_features",
            ))
        ):
            return self._to_device(enc), 0

        # The processor concatenates flattened patches from each image. Split
        # on CPU, so cached frames never need a second pixel upload or ViT pass.
        torch = self._torch
        sizes = grid.prod(-1).tolist()
        if len(sizes) != len(images) or sum(sizes) != len(pixels) or min(sizes) <= 0:
            raise ValueError("Omni image grid does not match the frame patch counts")
        inp = self._to_device({k: v for k, v in enc.items() if k != "pixel_values"})
        keys = [hashlib.sha256(raw).hexdigest() for raw in image_bytes]
        features: list[Any] = [None] * len(keys)
        missing = []
        for idx, key in enumerate(keys):
            cached = session.get_vision(key)
            if cached is not None and torch.equal(cached[1], grid[idx:idx + 1]):
                features[idx] = cached[0]
            else:
                missing.append(idx)
        with torch.no_grad():
            if missing:
                # Use the native batch on a cold two-frame turn. Separate ViT
                # calls can round differently from the ordinary pixel path.
                batch, batch_grid = pixels, inp["image_grid_thw"]
                if len(missing) != len(keys):
                    chunks = pixels.split(sizes)
                    batch = torch.cat([chunks[i] for i in missing])
                    batch_grid = batch_grid[missing]
                output = base.get_image_features(
                    batch.to(device=self._device, dtype=self._dtype), batch_grid, return_dict=True,
                )
                pooled = getattr(output, "pooler_output", None)
                if not isinstance(pooled, (tuple, list)) or len(pooled) != len(missing):
                    return self._to_device(enc), 0
                for idx, value in zip(missing, pooled):
                    features[idx] = value
                    session.cache_vision(keys[idx], value, grid[idx:idx + 1].clone())

            ids = inp["input_ids"]
            embeds = base.get_input_embeddings()(ids)
            visual = torch.cat(features, dim=0).to(device=embeds.device, dtype=embeds.dtype)
            mask, _, _ = base.get_placeholder_mask(ids, inputs_embeds=embeds, image_features=visual)
            inp["inputs_embeds"] = embeds.masked_scatter(mask, visual)
        return inp, len(keys) - len(missing)

    @staticmethod
    def _media_inputs(inp: dict[str, Any]) -> dict[str, Any]:
        # Pass the token IDs too. The Thinker needs them for audio placeholders
        # and uses the explicit 3D positions computed by the caller.
        names = ("pixel_values", "inputs_embeds", "image_grid_thw", "input_features", "feature_attention_mask")
        return {name: inp[name] for name in names if inp.get(name) is not None}

    def _build_turn_prompt(
        self,
        *,
        is_incremental: bool,
        task: str,
        screen_size: tuple[int, int],
        num_images: int,
        has_audio: bool,
        history_lines: list[str],
        user_messages: list[str],
        instructions: str,
        observation: str = "",
    ) -> str:
        sw, sh = screen_size
        user_lines: list[str] = []
        if is_incremental:
            if has_audio:
                user_lines.append("Listen to the spoken instruction in the audio clip and act on the screenshot.")
            if task.strip():
                user_lines.append(f"Task: {task}")
            if history_lines:
                user_lines.append(f"Previous step result: {history_lines[-1]}")
            if user_messages:
                user_lines.append("New instructions from the user (highest priority):")
                user_lines.extend(f"- {m}" for m in user_messages[-4:])
        else:
            if num_images >= 2:
                user_lines.append(
                    "You see two screenshots in order: the previous observation, then the current observation."
                )
            if has_audio:
                user_lines.append("Listen to the spoken instruction in the audio clip and act on the screenshot.")
            if task.strip():
                user_lines.append(f"Task: {task}")
            user_lines.append(f"Screen size: {sw}x{sh} pixels.")
            if instructions.strip():
                user_lines.append(f"Custom instructions: {instructions.strip()}")
            if history_lines:
                user_lines.append("Previous steps:")
                user_lines.extend(f"- {h}" for h in history_lines[-10:])
            if user_messages:
                user_lines.append("New instructions from the user (highest priority):")
                user_lines.extend(f"- {m}" for m in user_messages[-4:])

        if observation:
            user_lines.append(observation)
        if self.compact:
            user_lines.append("What is the next action? Reply with one compact command line only.")
        else:
            user_lines.append("What is the next action? Reply with the JSON object only.")

        return self._media_prefix(num_images, has_audio) + "\n".join(user_lines) + "<|im_end|>\n<|im_start|>assistant\n"

    def _speech_tokens(self) -> str:
        return f"<|audio_bos|>{self._audio_token}<|audio_eos|>"

    def _media_prefix(self, num_images: int, has_audio: bool) -> str:
        media_prefix = "".join(f"<|vision_bos|>{self._image_token}<|vision_eos|>" for _ in range(num_images))
        if has_audio:
            media_prefix += self._speech_tokens()
        return f"<|im_start|>user\n{media_prefix}"

    def _decode_incremental(
        self,
        *,
        logits: Any,
        kv: Any,
        start_pos: int,
        max_new: int,
        cancel_event: threading.Event | None,
        on_line: Callable[[str], None] | None,
        live: LiveOmniInput | None = None,
        graph: DecodeGraph | None = None,
    ) -> tuple[str, int, int]:
        """Greedy decoding with cancellation and optional line streaming between tokens."""
        torch = self._torch
        tok = self._processor.tokenizer
        stop_strings = ("\nHuman:", "\nUser:", "\nAssistant:", "\n\n") if self.compact else ()

        next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        gen_ids: list[int] = []
        cur_pos = int(start_pos)
        decoded_text = ""
        emitted_lines = 0
        hit_stop = False

        for _ in range(max_new):
            if cancel_event is not None and cancel_event.is_set():
                raise TurnCancelledError()
            if live:
                live.between_tokens()
            tid = int(next_tok.item())
            if tid in self._stop_ids:
                break
            gen_ids.append(tid)

            # Decode incrementally to check early-stop conditions and emit complete compact lines.
            decoded_text = tok.decode(gen_ids, skip_special_tokens=True)
            if self.compact:
                for ss in stop_strings:
                    idx = decoded_text.find(ss)
                    if idx >= 0:
                        decoded_text = decoded_text[:idx]
                        hit_stop = True
                        break
                if on_line is not None and "\n" in decoded_text:
                    # Only emit lines that are already terminated by a newline (safe to parse immediately).
                    parts = decoded_text.split("\n")
                    complete_lines = parts[:-1]
                    while emitted_lines < len(complete_lines):
                        line = complete_lines[emitted_lines].strip()
                        emitted_lines += 1
                        if line:
                            on_line(line)
            else:
                if _is_balanced_json_object(decoded_text):
                    hit_stop = True

            # Live responses are discarded after this proposal. Only stateful
            # eager decoding needs a final token committed for the next turn.
            if live and hit_stop:
                break
            if graph is not None:
                next_tok = graph.step(next_tok)
                cur_pos += 1
                continue

            # Commit the accepted token into kv so assistant history stays exact.
            cur_attn = torch.ones((1, int(kv.get_seq_length()) + 1), dtype=torch.long, device=self._device)
            tok_pos = torch.full((3, 1, 1), cur_pos, dtype=torch.long, device=self._device)
            with torch.no_grad():
                step_out = self._model(
                    input_ids=next_tok,
                    attention_mask=cur_attn,
                    position_ids=tok_pos,
                    past_key_values=kv,
                    use_cache=True,
                )
            cur_pos += 1
            if hit_stop:
                break
            next_tok = step_out.logits[:, -1, :].argmax(dim=-1, keepdim=True)

        if cancel_event is not None and cancel_event.is_set():
            raise TurnCancelledError()

        if self.compact:
            # A syntactically valid prefix can still be part of a number or a
            # longer entry. The final forward pass already predicted the next ID.
            if (len(gen_ids) == max_new and not hit_stop and decoded_text.rpartition("\n")[2].strip()
                    and int(next_tok.item()) not in self._stop_ids):
                raise ActionError("Local Omni truncated a command at the token limit")
            if on_line is not None:
                for line in decoded_text.split("\n")[emitted_lines:]:
                    if line.strip():
                        on_line(line.strip())

        return decoded_text.strip(), len(gen_ids), cur_pos

    def generate(
        self,
        *,
        task: str,
        screen_size: tuple[int, int],
        curr_jpeg: bytes,
        prev_jpeg: bytes | None,
        history_lines: list[str],
        user_messages: list[str],
        instructions: str,
        observation: str = "",
        audio_pcm16: bytes | None = None,
        session_state: _SessionKVState | None = None,
        cancel_event: threading.Event | None = None,
        on_line: Callable[[str], None] | None = None,
    ) -> tuple[str, int, int, float]:
        """Run one GPU inference turn and return ``(text, in_tokens, out_tokens, latency_ms)``."""
        self.ensure_loaded()
        torch = self._torch

        if cancel_event is not None and cancel_event.is_set():
            raise TurnCancelledError()

        has_audio = bool(audio_pcm16 and len(audio_pcm16) >= 3200)
        audio_list: list[Any] | None = None
        if has_audio and audio_pcm16 is not None:
            import numpy as np

            pcm = np.frombuffer(audio_pcm16, dtype=np.int16).astype(np.float32) / 32768.0
            audio_list = [pcm]

        with self._lock:
            if cancel_event is not None and cancel_event.is_set():
                raise TurnCancelledError()

            t0 = time.perf_counter()
            if session_state is not None and session_state.live is not None:
                return self._generate_live(
                    session_state, task, screen_size, curr_jpeg, prev_jpeg or b"", audio_pcm16 or b"", history_lines,
                    user_messages, instructions, cancel_event, on_line, t0, observation,
                )
            if self.kv_mode == "stateless" or self._system_prefix_kv is None:
                return self._generate_stateless(
                    task=task,
                    screen_size=screen_size,
                    curr_jpeg=curr_jpeg,
                    prev_jpeg=prev_jpeg,
                    history_lines=history_lines,
                    user_messages=user_messages,
                    instructions=instructions,
                    observation=observation,
                    audio_list=audio_list,
                    session_state=session_state,
                    cancel_event=cancel_event,
                    on_line=on_line,
                    t0=t0,
                )

            # Per-frame names and recovery feedback must not enter a retained
            # decoder prefix. The visual feature cache remains reusable.
            if observation and session_state is not None:
                session_state.reset_kv()
            use_stateful = self.kv_mode == "stateful" and session_state is not None and not observation
            rebased = False
            if use_stateful and session_state is not None:
                # Initialize or rebase when the sliding window cap is reached.
                need_init = session_state.kv is None
                need_rebase = (
                    not need_init
                    and (
                        session_state.turns_in_kv >= self.max_kv_turns
                        or int(session_state.kv.get_seq_length()) >= self.max_kv_tokens - 512
                    )
                )
                if need_init or need_rebase:
                    if need_rebase:
                        session_state.rebase_count += 1
                        rebased = True
                    session_state.kv = _clone_dynamic_cache(self._system_prefix_kv)
                    session_state.pos_cursor = self._system_prefix_len
                    session_state.turns_in_kv = 0
                kv = session_state.kv
                is_incremental = session_state.turns_in_kv > 0
                pre_turn_kv_len = int(kv.get_seq_length())
                pre_turn_pos = session_state.pos_cursor
            else:
                # Prefix mode: clone system prefix KV per turn (single-turn prompt layout).
                kv = _clone_dynamic_cache(self._system_prefix_kv)
                is_incremental = False
                pre_turn_kv_len = self._system_prefix_len
                pre_turn_pos = self._system_prefix_len

            # In stateful incremental mode, prev_frame is ALREADY in session.kv — only send curr_jpeg!
            if is_incremental:
                image_bytes = [curr_jpeg]
            else:
                image_bytes = [prev_jpeg, curr_jpeg] if prev_jpeg is not None else [curr_jpeg]

            delta_text = self._build_turn_prompt(
                is_incremental=is_incremental,
                task=task,
                screen_size=screen_size,
                num_images=len(image_bytes),
                has_audio=audio_list is not None,
                history_lines=history_lines,
                user_messages=user_messages,
                instructions=instructions,
                observation=observation,
            )

            inp, vis_hits = self._prepare_multimodal(delta_text, image_bytes, audio_list, session_state)

            delta_ids = inp["input_ids"]
            delta_len = int(delta_ids.shape[1])
            grid_thw = inp.get("image_grid_thw")
            feat_mask = inp.get("feature_attention_mask")
            audio_lens = torch.sum(feat_mask, dim=1) if feat_mask is not None else None

            rel_pos, _ = self._base_model.get_rope_index(
                input_ids=delta_ids,
                image_grid_thw=grid_thw,
                attention_mask=inp["attention_mask"],
                audio_seqlens=audio_lens,
            )
            delta_pos = rel_pos + pre_turn_pos
            max_pos_in_delta = int(delta_pos.max().item())
            full_attn = torch.ones((1, pre_turn_kv_len + delta_len), dtype=torch.long, device=self._device)

            fwd_kwargs: dict[str, Any] = {
                "input_ids": delta_ids,
                "attention_mask": full_attn,
                "position_ids": delta_pos,
                "past_key_values": kv,
                "use_cache": True,
            }
            fwd_kwargs.update(self._media_inputs(inp))

            try:
                t_pf0 = time.perf_counter()
                with torch.no_grad():
                    out = self._model(**fwd_kwargs)
                t_pf1 = time.perf_counter()

                max_new = 32 if self.compact else self.max_new_tokens
                text, out_tok, cur_pos = self._decode_incremental(
                    logits=out.logits,
                    kv=kv,
                    start_pos=max_pos_in_delta + 1,
                    max_new=max_new,
                    cancel_event=cancel_event,
                    on_line=on_line,
                )

                if use_stateful and session_state is not None:
                    # Commit <|im_end|>\n into the live KV so the next user turn starts cleanly.
                    close_ids = self._close_turn_ids
                    close_len = int(close_ids.shape[1])
                    close_pos = (
                        torch.arange(cur_pos, cur_pos + close_len, device=self._device, dtype=torch.long)
                        .view(1, 1, -1)
                        .expand(3, 1, -1)
                    )
                    close_attn = torch.ones(
                        (1, int(kv.get_seq_length()) + close_len), dtype=torch.long, device=self._device
                    )
                    with torch.no_grad():
                        _ = self._model(
                            input_ids=close_ids,
                            attention_mask=close_attn,
                            position_ids=close_pos,
                            past_key_values=kv,
                            use_cache=True,
                        )
                    session_state.pos_cursor = cur_pos + close_len
                    session_state.turns_in_kv += 1
            except (TurnCancelledError, ActionError):
                if use_stateful and session_state is not None:
                    _rollback_dynamic_cache(kv, pre_turn_kv_len)
                    session_state.pos_cursor = pre_turn_pos
                    logger.info(
                        "Interrupted turn rolled back KV to %d tokens (pos=%d)",
                        pre_turn_kv_len,
                        pre_turn_pos,
                    )
                raise

            latency_ms = (time.perf_counter() - t0) * 1000.0
            pf_ms = (t_pf1 - t_pf0) * 1000.0
            logger.debug(
                "kv_mode=%s inc=%s rebased=%s vis_hits=%d/%d delta=%d kv=%d pf=%.0fms tot=%.0fms",
                self.kv_mode,
                is_incremental,
                rebased,
                vis_hits,
                len(image_bytes),
                delta_len,
                int(kv.get_seq_length()),
                pf_ms,
                latency_ms,
            )
            return text, delta_len, out_tok, latency_ms

    def prefetch_vision(self, state: _SessionKVState, jpeg: bytes) -> bool:
        """Keep vision moving during decode without re-encoding an unchanged utterance."""
        with self._torch.no_grad():
            inp, _ = self._prepare_multimodal(self._media_prefix(1, False), [jpeg], None, state)
            if "inputs_embeds" not in inp:
                return False
            if self._device.type == "cuda":
                self._torch.cuda.current_stream(self._device).synchronize()
            return True

    def _forward_prefix(self, inp: dict[str, Any], pos: Any, base: MediaPrefix,
                        *, crop: int | None = None, private: bool = False) -> MediaPrefix:
        """Commit one complete media segment without mutating its reusable KV."""
        torch = self._torch
        ids = inp["input_ids"]
        length = ids.shape[1]
        kv = base.cache if private else _clone_dynamic_cache(base.cache)
        if crop is not None:
            remove = int(kv.get_seq_length()) - crop
            if remove <= 0:
                raise ValueError("Expected a provisional audio tail")
            # Both legacy and current DynamicCache accept negative deltas.
            kv.crop(-remove)
            if int(kv.get_seq_length()) != crop:
                raise ValueError("Unexpected audio cache boundary")
        total = int(kv.get_seq_length()) + length
        attention = torch.ones((1, total), dtype=torch.long, device=self._device)
        media = self._media_inputs(inp)
        if (self._prefix_language is not None and "inputs_embeds" in media
                and "pixel_values" not in media and "input_features" not in media):
            # The towers already filled the placeholders. Only KV is consumed
            # here, so avoid allocating a vocabulary tensor for every patch.
            self._prefix_language(inputs_embeds=media["inputs_embeds"], position_ids=pos,
                                  attention_mask=attention, past_key_values=kv, use_cache=True, return_dict=True)
        else:
            self._model(input_ids=ids, position_ids=pos, attention_mask=attention, past_key_values=kv,
                        use_cache=True, **media)
        # .item() synchronizes the forward before reporting device progress.
        cursor = int(pos.max().item()) + 1
        if int(kv.get_seq_length()) != total:
            raise ValueError("Omni did not commit the expected prefix")
        return MediaPrefix(kv, cursor, base.tokens + length)

    def _prepare_speech(self, pcm: bytes, prior: SpeechFeatures | None) -> tuple[SpeechFeatures, int]:
        """Only the audio tower output is independent of the current image."""
        import numpy as np

        audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        enc = self._processor(text=[self._speech_tokens()], audio=[audio], return_tensors="pt")
        if enc.get("feature_attention_mask") is None or enc.get("input_features") is None:
            raise ValueError("Omni processor omitted the audio features")
        return encode_speech(self._base_model, self._torch, self._to_device(enc), self._audio_window, prior)

    def prefill_media(
        self, state: _SessionKVState, jpeg: bytes, pcm: bytes, previous: bytes = b"",
        *, visual: MediaPrefix | None = None, speech: SpeechFeatures | None = None,
        prior: MediaPrefix | None = None,
    ) -> MediaPrefix:
        """Reuse verified audio windows, with language KV tied to the same visual input."""
        torch = self._torch
        with torch.no_grad():
            if visual is None:
                images = [previous, jpeg] if previous else [jpeg]
                inp, _ = self._prepare_multimodal(self._media_prefix(len(images), False), images, None, state)
                pos, _ = self._base_model.get_rope_index(
                    input_ids=inp["input_ids"], image_grid_thw=inp["image_grid_thw"],
                    attention_mask=inp["attention_mask"],
                )
                base = MediaPrefix(self._system_prefix_kv, self._system_prefix_len, 0)
                visual = self._forward_prefix(inp, pos + base.position, base)
            if not pcm:
                return visual

            # Qwen2.5-Omni uses ordinary sequential positions on all three
            # M-RoPE axes for standalone speech following the image EOS.
            reused = 0
            if speech is None:
                speech, reused = self._prepare_speech(pcm, prior.speech if prior else None)
            inputs = speech.inputs
            base, crop, keep = visual, None, 0
            if (reused and prior and prior.visual is visual and callable(getattr(prior.cache, "crop", None))):
                # Keep BOS and the stable audio features. Discard the open
                # window and old EOS in a private copy before appending.
                keep = 1 + reused
                crop = int(visual.cache.get_seq_length()) + keep
                base = MediaPrefix(prior.cache, visual.position + keep, visual.tokens + keep)
            # Keep language prefill shapes stable across packet schedules.
            # After the first segment the working cache is already private.
            full = base
            start = keep
            for end in (*speech.boundaries, inputs["input_ids"].shape[1]):
                if end <= start:
                    continue
                part = {k: v[:, start:end] for k, v in inputs.items()} if speech.boundaries else inputs
                pos = torch.arange(full.position, full.position + end - start, device=self._device)
                full = self._forward_prefix(
                    part, pos.view(1, 1, -1).expand(3, 1, -1), full,
                    crop=crop if start == keep else None, private=start != keep,
                )
                start = end
            full.visual = visual
            full.encoder_tokens_reused = reused
            full.decoder_tokens_reused = reused if crop is not None else 0
            if "inputs_embeds" in inputs:
                full.speech = speech
            return full

    def _generate_live(
        self, state: _SessionKVState, task: str, screen_size: tuple[int, int], jpeg: bytes, previous: bytes, pcm: bytes,
        history_lines: list[str], user_messages: list[str], instructions: str,
        cancel: threading.Event | None, on_line: Callable[[str], None] | None, t0: float,
        observation: str = "",
    ) -> tuple[str, int, int, float]:
        live = state.live
        assert live is not None
        images = 2 if previous else 1
        media = live.bind(jpeg, pcm, previous)
        if cancel and cancel.is_set():
            raise TurnCancelledError()
        prompt = self._build_turn_prompt(
            is_incremental=False, task=task, screen_size=screen_size, num_images=images, has_audio=bool(pcm),
            history_lines=history_lines, user_messages=user_messages, instructions=instructions, observation=observation,
        )
        suffix = prompt.removeprefix(self._media_prefix(images, bool(pcm)))
        ids = self._processor.tokenizer(suffix, return_tensors="pt", add_special_tokens=False)["input_ids"]
        ids = ids.to(self._device)
        torch = self._torch
        length = ids.shape[1]
        with torch.no_grad():
            kv = _clone_dynamic_cache(media.cache)
            positions = torch.arange(media.position, media.position + length, device=self._device)
            attention = torch.ones((1, int(kv.get_seq_length()) + length), device=self._device, dtype=torch.long)
            out = self._model(input_ids=ids, position_ids=positions.view(1, 1, -1).expand(3, 1, -1),
                              attention_mask=attention, past_key_values=kv, use_cache=True)
            budget = 32 if self.compact else self.max_new_tokens
            cursor = media.position + length
            graph = self._decode_graph
            try:
                if graph is not None and not graph.restore(kv, cursor, budget):
                    graph = None
                text, tokens, _ = self._decode_incremental(
                    logits=out.logits, kv=kv, start_pos=cursor, max_new=budget,
                    cancel_event=cancel, on_line=on_line, live=live, graph=graph,
                )
            finally:
                if graph is not None:
                    graph.clear()
        return text, media.tokens + length, tokens, (time.perf_counter() - t0) * 1000

    def _generate_stateless(
        self,
        *,
        task: str,
        screen_size: tuple[int, int],
        curr_jpeg: bytes,
        prev_jpeg: bytes | None,
        history_lines: list[str],
        user_messages: list[str],
        instructions: str,
        audio_list: list[Any] | None,
        session_state: _SessionKVState | None,
        cancel_event: threading.Event | None,
        on_line: Callable[[str], None] | None,
        t0: float,
        observation: str = "",
    ) -> tuple[str, int, int, float]:
        from transformers.cache_utils import DynamicCache

        torch = self._torch
        image_bytes = [prev_jpeg, curr_jpeg] if prev_jpeg is not None else [curr_jpeg]
        user_delta = self._build_turn_prompt(
            is_incremental=False,
            task=task,
            screen_size=screen_size,
            num_images=len(image_bytes),
            has_audio=audio_list is not None,
            history_lines=history_lines,
            user_messages=user_messages,
            instructions=instructions,
            observation=observation,
        )
        full_text = f"<|im_start|>system\n{self.system_prompt}<|im_end|>\n{user_delta}"
        inp, _ = self._prepare_multimodal(full_text, image_bytes, audio_list, session_state)
        in_ids = inp["input_ids"]
        in_len = int(in_ids.shape[1])
        grid_thw = inp.get("image_grid_thw")
        feat_mask = inp.get("feature_attention_mask")
        audio_lens = torch.sum(feat_mask, dim=1) if feat_mask is not None else None
        pos, _ = self._base_model.get_rope_index(
            input_ids=in_ids,
            image_grid_thw=grid_thw,
            attention_mask=inp["attention_mask"],
            audio_seqlens=audio_lens,
        )
        kv = DynamicCache()
        fwd_kwargs: dict[str, Any] = {
            "input_ids": in_ids,
            "attention_mask": inp["attention_mask"],
            "position_ids": pos,
            "past_key_values": kv,
            "use_cache": True,
        }
        fwd_kwargs.update(self._media_inputs(inp))

        with torch.no_grad():
            out = self._model(**fwd_kwargs)
        max_new = 32 if self.compact else self.max_new_tokens
        text, out_tok, _ = self._decode_incremental(
            logits=out.logits,
            kv=kv,
            start_pos=int(pos.max().item()) + 1,
            max_new=max_new,
            cancel_event=cancel_event,
            on_line=on_line,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return text, in_len, out_tok, latency_ms


def _invalid_reply() -> AdapterEvent:
    return AdapterEvent("error", {
        "code": INVALID_ACTION,
        "message": "Local Omni returned an invalid or incomplete action. Check the last step before retrying.",
        "retryable": False,
    })


class _LocalOmniSession(AdapterSession):
    """Per-session stateful wrapper holding KV cache, vision cache, audio buffer, and cancel events."""

    def __init__(self, cfg: SessionConfig, runtime: _LocalOmniRuntime, *, single_frame: bool = False) -> None:
        self.cfg = cfg
        self.runtime = runtime
        self.single_frame = single_frame
        self._state = _SessionKVState()
        if cfg.media:
            if single_frame:
                cfg.media.temporal = False
            self._state.live = LiveOmniInput(cfg.media, runtime, self._state)
        self._cancelled_turns: deque[str] = deque(maxlen=128)
        self._active_cancels: dict[str, threading.Event] = {}
        self._latest_frame: FramePacket | None = None
        # Keep up to ~6 seconds of 16 kHz mono PCM16 audio in RAM (192 KB).
        self._audio_buf = bytearray()
        self._max_audio_bytes = 16000 * 2 * 6

    async def push_frame(self, frame: FramePacket) -> None:
        if frame.session_id != self.cfg.session_id:
            raise ValueError("Frame session does not match session")
        if self._latest_frame is not None and frame.frame_seq < self._latest_frame.frame_seq:
            return
        self._latest_frame = frame
        if self._state.live:
            self._state.live.offer(frame)

    async def media_changed(self) -> None:
        if self._state.live:
            self._state.live.offer()

    async def clear_goal(self) -> None:
        if self._state.live:
            self._state.live.clear_goal()

    async def push_audio(self, pcm16: bytes) -> None:
        if not pcm16:
            return
        self._audio_buf.extend(pcm16)
        if len(self._audio_buf) > self._max_audio_bytes:
            del self._audio_buf[: len(self._audio_buf) - self._max_audio_bytes]

    async def infer(self, req: TurnRequest) -> AsyncIterator[AdapterEvent]:
        if req.turn_id in self._cancelled_turns:
            raise asyncio.CancelledError()
        if not observation_identity_valid(
            self.cfg.session_id,
            req,
            self._latest_frame,
            strict_seq=False,
            require_frame_session=False,
        ):
            err = ProtocolError(
                STALE_OBSERVATION,
                "Requested observation does not match the session and frame",
                retryable=False,
            )
            yield AdapterEvent("error", err.to_error_dict())
            return
        if frame_identity_stale(req.frame, self._latest_frame):
            err = ProtocolError(
                STALE_OBSERVATION,
                "Observation changed before inference",
                retryable=False,
            )
            yield AdapterEvent("error", err.to_error_dict())
            return

        cancel_ev = threading.Event()
        self._active_cancels[req.turn_id] = cancel_ev

        hist_lines: list[str] = []
        for item in req.history[-10:]:
            desc = item.get("describe") or item.get("action", {}).get("type", "?")
            ok = "ok" if item.get("ok") else "FAILED"
            hist_lines.append(f"{desc} -> {ok}: {item.get('detail', '')}")

        audio_snapshot: bytes | None = None
        if self.cfg.media and self.cfg.media.complete:
            audio_snapshot = bytes(self.cfg.media.pcm)
        elif self._audio_buf:
            audio_snapshot = bytes(self._audio_buf)
            if not self.cfg.requires_clip:
                self._audio_buf.clear()
        if self.cfg.requires_clip and (not audio_snapshot or len(audio_snapshot) < 3200):
            self._active_cancels.pop(req.turn_id, None)
            yield AdapterEvent("error", {
                "code": MODEL_UNAVAILABLE, "message": "Missing or truncated audio clip.", "retryable": False,
            })
            return

        frame_w, frame_h = int(req.frame.width), int(req.frame.height)
        loop = asyncio.get_running_loop()
        line_queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

        def on_line(line: str) -> None:
            loop.call_soon_threadsafe(line_queue.put_nowait, ("line", line))

        def _worker() -> None:
            try:
                res = self.runtime.generate(
                    task=self.cfg.task,
                    screen_size=(frame_w, frame_h),
                    curr_jpeg=req.frame.data,
                    prev_jpeg=(req.prev_frame.data if not self.single_frame and req.include_prev
                               and req.prev_frame is not None else None),
                    history_lines=hist_lines,
                    user_messages=list(req.user_messages),
                    instructions=self.cfg.instructions,
                    observation=control_context(req.metadata, pixels=(frame_w, frame_h)),
                    audio_pcm16=audio_snapshot,
                    session_state=self._state,
                    cancel_event=cancel_ev,
                    on_line=on_line if self.runtime.compact else None,
                )
                loop.call_soon_threadsafe(line_queue.put_nowait, ("done", res))
            except TurnCancelledError:
                loop.call_soon_threadsafe(line_queue.put_nowait, ("cancelled", None))
            except Exception as exc:  # noqa: BLE001
                loop.call_soon_threadsafe(line_queue.put_nowait, ("error", exc))

        live = self._state.live
        if live is not None:
            live.begin_turn(req.turn_id, req.obs_seq)
        worker_fut = asyncio.to_thread(_worker)
        worker_task = asyncio.create_task(worker_fut)

        action_count = 0
        finish_reason = "actions"
        streamed_lines = False
        pending_thought = ""

        try:
            while True:
                kind, payload = await line_queue.get()
                if kind == "line":
                    if req.turn_id in self._cancelled_turns or cancel_ev.is_set():
                        raise asyncio.CancelledError()
                    line = str(payload).strip()
                    if not line:
                        continue
                    if line.lower().startswith("think:"):
                        pending_thought = line.split(":", 1)[1].strip()
                        if pending_thought:
                            yield AdapterEvent("thought", {"text": pending_thought})
                        continue
                    try:
                        acts = parse_compact_commands(line, frame_w, frame_h)
                    except ActionError:
                        # Defer unparseable partial lines to final parse pass.
                        continue
                    for a in acts:
                        try:
                            norm_action = action_pixel_to_norm1000(a, frame_w, frame_h)
                        except ProtocolError:
                            yield _invalid_reply()
                            return
                        if (
                            live is None
                            and self._latest_frame is not None
                            and self._latest_frame.frame_seq > req.obs_seq
                            and await asyncio.to_thread(
                                scene_changed_packets, req.frame, self._latest_frame, norm_action,
                            )
                        ) or (
                            self._latest_frame is not None
                            and frame_identity_stale(req.frame, self._latest_frame)
                        ):
                            err = ProtocolError(
                                STALE_OBSERVATION,
                                "Screen changed before dispatch",
                                retryable=False,
                            )
                            yield AdapterEvent("error", err.to_error_dict())
                            return
                        yield AdapterEvent(
                            "action",
                            {"action": norm_action, "thought": pending_thought, "message": ""},
                        )
                        pending_thought = ""
                        action_count += 1
                        streamed_lines = True
                        if norm_action["type"] in TERMINAL_ACTION_TYPES:
                            finish_reason = norm_action["type"]
                            cancel_ev.set()
                            break
                elif kind == "cancelled":
                    raise asyncio.CancelledError()
                elif kind == "error":
                    if isinstance(payload, ActionError):
                        yield _invalid_reply()
                        return
                    yield AdapterEvent(
                        "error",
                        {"code": MODEL_UNAVAILABLE, "message": f"Local Omni inference failed: {payload}", "retryable": False},
                    )
                    return
                elif kind == "done":
                    raw_text, in_tok, out_tok, latency_ms = payload
                    break
        finally:
            cancel_ev.set()
            try:
                await worker_task
            except Exception:  # noqa: BLE001
                pass
            finally:
                if live is not None:
                    live.end_turn(req.turn_id)
                self._active_cancels.pop(req.turn_id, None)

        if req.turn_id in self._cancelled_turns:
            raise asyncio.CancelledError()

        logger.info(
            "Local Omni step %d [%s] (%d in / %d out tok, kv=%d, %.0f ms)",
            req.step,
            self.runtime.kv_mode,
            in_tok,
            out_tok,
            int(self._state.kv.get_seq_length()) if self._state.kv is not None else 0,
            latency_ms,
        )

        if not streamed_lines:
            try:
                if self.runtime.compact:
                    actions = parse_compact_commands(raw_text, frame_w, frame_h)
                    plans = [ParsedPlan(action=a) for a in actions]
                else:
                    plans = parse_plans(raw_text, frame_w, frame_h)
            except ActionError:
                yield _invalid_reply()
                return

            for plan in plans:
                try:
                    norm_action = action_pixel_to_norm1000(plan.action, frame_w, frame_h)
                except ProtocolError:
                    yield _invalid_reply()
                    return
                if (
                    live is None
                    and self._latest_frame is not None
                    and self._latest_frame.frame_seq > req.obs_seq
                    and await asyncio.to_thread(
                        scene_changed_packets, req.frame, self._latest_frame, norm_action,
                    )
                ) or (
                    self._latest_frame is not None
                    and frame_identity_stale(req.frame, self._latest_frame)
                ):
                    err = ProtocolError(
                        STALE_OBSERVATION,
                        "Screen changed before dispatch",
                        retryable=False,
                    )
                    yield AdapterEvent("error", err.to_error_dict())
                    return
                if plan.thought:
                    yield AdapterEvent("thought", {"text": plan.thought})
                if plan.message:
                    yield AdapterEvent("message", {"text": plan.message})
                yield AdapterEvent(
                    "action",
                    {"action": norm_action, "thought": plan.thought, "message": plan.message},
                )
                action_count += 1
                if norm_action["type"] in TERMINAL_ACTION_TYPES:
                    finish_reason = norm_action["type"]
                    break

        yield AdapterEvent(
            "usage",
            {"input_tokens": in_tok, "output_tokens": out_tok, "total_tokens": in_tok + out_tok},
        )
        yield AdapterEvent(
            "turn_completed",
            {"finish_reason": finish_reason, "action_count": action_count},
        )

    async def cancel(self, turn_id: str) -> None:
        if turn_id:
            self._cancelled_turns.append(turn_id)
            ev = self._active_cancels.get(turn_id)
            if ev is not None:
                ev.set()

    async def close(self) -> None:
        for ev in list(self._active_cancels.values()):
            ev.set()
        self._active_cancels.clear()
        self._audio_buf.clear()
        if self._state.live:
            await self._state.live.close()
            self._state.live = None
        self._latest_frame = None
        self._state.release()


class LocalOmniAdapter(InferenceAdapter):
    """Serves a stateful local 4-bit quantized Qwen2.5-Omni Thinker + LoRA over openskydive.gateway.v1."""

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_OMNI_BASE_MODEL,
        adapter_id: str | None | EllipsisType = ...,
        load_in_4bit: bool = True,
        dtype_name: str = "bf16",
        device: str = "cuda",
        image_max_pixels: int | None = None,
        max_new_tokens: int = 160,
        compact: bool | None = None,
        kv_mode: str = "auto",
        max_kv_turns: int = 4,
        max_kv_tokens: int | None = None,
        swa_window: int = 0,
        swa_global_every: int = 6,
        route: str = "local-omni-3b-4bit",
        profiles: tuple[str, ...] = ("auto", "local", "realtime", "low-latency"),
        priority: int = 10,
        wide_decoder: bool = False,
    ) -> None:
        # An omitted adapter uses the legacy JSON default. Explicit None or
        # an empty string still requests the base weights without any adapter.
        info = export_metadata(resolve_local_omni_path(model_id))
        self.v4_export = info.get("preset") == V4_PRESET
        if adapter_id is ...:
            adapter_id = None if self.v4_export else DEFAULT_OMNI_ADAPTER
        v4_adapter = _is_v4_adapter(adapter_id)
        v4 = self.v4_export or v4_adapter
        if self.v4_export:
            if adapter_id:
                raise ValueError("The v4-1080 export already includes both LoRAs. Omit --adapter.")
        elif v4_adapter:
            parent = Path(str(info.get("adapter") or "")).name
            if (Path(model_id).name == Path(DEFAULT_OMNI_BASE_MODEL).name
                    or (parent and parent != Path(COMPACT_V2_ADAPTER).name)):
                raise ValueError("V4 needs compact-v2 first. Export the two adapters with --preset v4-1080.")
        if v4:
            compact = True
            if kv_mode == "auto":
                kv_mode = "prefix"
        if image_max_pixels is None:
            image_max_pixels = V4_MAX_PIXELS if v4 else 262_144
        if max_kv_tokens is None:
            max_kv_tokens = 8192 if v4 else 4096
        auto_compact = "compact" in (adapter_id or "").lower() if compact is None else bool(compact)
        self.route = route
        self.profiles = profiles
        self.priority = priority
        self._runtime = _LocalOmniRuntime(
            model_id=model_id,
            adapter_id=adapter_id,
            load_in_4bit=load_in_4bit,
            dtype_name=dtype_name,
            device=device,
            image_max_pixels=image_max_pixels,
            max_new_tokens=max_new_tokens,
            compact=auto_compact,
            kv_mode=kv_mode,
            max_kv_turns=max_kv_turns,
            max_kv_tokens=max_kv_tokens,
            swa_window=swa_window,
            swa_global_every=swa_global_every,
            wide_decoder=wide_decoder,
        )
        self._caps = AdapterCapabilities(
            vision=True,
            streaming_actions=True,
            temporal_frames=1 if v4 else 2,
            audio=True,
            live_vision=self._runtime.kv_mode != "stateless",
            incremental_audio=self._runtime.kv_mode != "stateless",
            coordinate_space=COORDINATE_SPACE,
            max_fps=4,
            max_frame_width=1920 if image_max_pixels >= 1920 * 1080 else 1280,
            modes=("step", "realtime"),
        )

    def preload(self) -> None:
        """Synchronously load model weights and prefill system prefix KV onto GPU."""
        self._runtime.ensure_loaded()

    def capabilities(self) -> AdapterCapabilities:
        return self._caps

    async def open(self, cfg: SessionConfig) -> AdapterSession:
        return _LocalOmniSession(cfg, self._runtime, single_frame=self._caps.temporal_frames == 1)
