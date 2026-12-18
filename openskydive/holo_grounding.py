"""Optional offline Holo-3.1 point locator. No action selection or execution.

The fast path specializes one unpadded image and one JSON point per request.
It uses Qwen3.5's separate full-attention and recurrent caches. Keep the normal
Transformers path for other versions and devices without CUDA Graph support.
"""

from __future__ import annotations

import json
import logging
import math
import os
from pathlib import Path
from threading import Lock
from typing import Any, Callable

from PIL import Image

from .omni_images import configure_image_pixels

logger = logging.getLogger(__name__)


def location_prompt(target: str) -> str:
    """Request Holo's native integer point representation in the range 0..1000."""
    props = {
        axis: {
            "description": f"{axis.upper()} coordinate as integer in [0, 1000]",
            "maximum": 1000,
            "minimum": 0,
            "title": axis.upper(),
            "type": "integer",
        }
        for axis in ("x", "y")
    }
    schema = {"properties": props, "required": ["x", "y"], "title": "VisualLocalizerOutput", "type": "object"}
    return (
        "Localize an element on the GUI image according to the provided target and output a click position.\n"
        f" * You must output a valid JSON following the format: {schema}\n Your target is:\n{target}"
    )


def parse_location(raw: str) -> tuple[int, int] | None:
    """Reject malformed, duplicate, extra or out-of-frame point fields."""

    def obj(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        if len(pairs) != 2:
            raise ValueError("expected exactly two keys")
        return dict(pairs)

    try:
        point = json.loads(raw, object_pairs_hook=obj)
    except (TypeError, ValueError, RecursionError):
        return None
    if not isinstance(point, dict) or set(point) != {"x", "y"}:
        return None
    if any(type(v) is not int or not 0 <= v < 1000 for v in point.values()):
        return None
    return point["x"], point["y"]


def location_pixels(point: tuple[int, int], size: tuple[int, int]) -> tuple[int, int]:
    """Map a validated Holo point to the input image, using the native floor convention."""
    return int(point[0] / 1000 * size[0]), int(point[1] / 1000 * size[1])


def _generation_end_ids(model: Any, tokenizer: Any) -> list[int]:
    # Holo's checkpoint and chat tokenizer can have different end tokens.
    # Both terminate the point, otherwise generate can continue into another turn.
    configured = model.generation_config.eos_token_id
    ids = list(configured) if isinstance(configured, (list, tuple)) else [configured]
    ids.append(tokenizer.eos_token_id)
    return sorted({token for token in ids if isinstance(token, int) and token >= 0})


class _CoordinateTokens:
    """Only score digits and separators. Literal JSON syntax is deterministic."""

    def __init__(self, tokenizer: Any):
        pieces = ['{"x":', ',"y":', '}']
        self.parts = [tokenizer.encode(s, add_special_tokens=False) for s in pieces]
        numbers = [tokenizer.encode(str(n), add_special_tokens=False) for n in range(10)]
        if any(len(ids) != 1 for ids in numbers) or any(
            not ids or tokenizer.decode(ids) != s for ids, s in zip(self.parts, pieces)
        ):
            raise ValueError("unexpected coordinate tokenizer")
        self.digits = [ids[0] for ids in numbers]
        self.vocab = sorted(set(self.digits + [self.parts[1][0], self.parts[2][0]]))
        if len(self.vocab) != 12:
            raise ValueError("ambiguous coordinate tokens")
        self.index = {token: i for i, token in enumerate(self.vocab)}

    def decode(self, step: Any, *, after_prefix: Any = None) -> tuple[int, int] | None:
        coords = []
        for axis in range(2):
            if axis == 0 and after_prefix is not None:
                scores = after_prefix
            else:
                for token in self.parts[axis]:
                    scores = step(token)
            stop = self.parts[axis + 1][0]
            n = 0
            for i in range(4):
                candidates = self.digits if i == 0 else self.digits[:min(10, 1001 - n * 10)] + [stop]
                values = scores.tolist()
                if not all(math.isfinite(v) for v in values):
                    raise ValueError("non-finite coordinate logits")
                # Greedy decoding breaks ties by lowest token ID.
                token = max(candidates, key=lambda tok: (values[self.index[tok]], -tok))
                if token == stop:
                    break
                n = 10 * n + self.digits.index(token)
                final = n == 0 or n > 100
                if axis == 0 or not final:
                    scores = step(token)
                if final:
                    break
            if n >= 1000:
                return None
            coords.append(n)
        return coords[0], coords[1]


def _cache_argument(transformers_version: str, torch_version: str) -> str | None:
    """Select only cache layouts exercised with the single-token graph."""
    if torch_version.split("+")[0] != "2.14.0":
        return None
    return {"5.17.0": "past_key_values", "5.24.1": "cache"}.get(transformers_version)


def _merge_holo_adapter(model: Any, directory: Path) -> Any:
    """Merge the local Holo 4B LoRA on CPU before capturing any CUDA graphs."""
    from .gateway.lora import load_checked_lora, local_lora

    weights = local_lora(str(directory))
    if getattr(model, "is_quantized", False) or model.config.text_config.hidden_size != 2560:
        raise ValueError("Holo 4B LoRA requires an unquantized Holo-3.1-4B base")
    wrapped = load_checked_lora(model, str(directory), weights, expected_base="Hcompany/Holo-3.1-4B")
    return wrapped.merge_and_unload(safe_merge=True)


class _Graph:
    """Replay a single language token on the GPU, resetting all state per image."""

    def __init__(self, torch: Any, model: Any, tokenizer: Any, limit: int, *, cache_arg: str):
        from transformers import StaticCache

        self.torch = torch
        self.core = model.model
        self.cache_arg = cache_arg
        self.llm = model.model.language_model
        cfg = model.config.text_config
        self.kinds = cfg.layer_types
        self.limit = limit
        self.cache = StaticCache(config=cfg, max_cache_len=limit)
        self.tokens = _CoordinateTokens(tokenizer)
        # Only the output rows for the coordinate grammar are needed on the GPU.
        self.weight = model.lm_head.weight.detach()[self.tokens.vocab].contiguous().to("cuda")
        self.arg = torch.zeros((1, 1), dtype=torch.long, device="cuda")
        self.offset = torch.zeros((1,), dtype=torch.long, device="cuda")
        self.delta = torch.zeros_like(self.offset)
        self.slots = torch.arange(limit, device="cuda")
        self.graph = None

    def _restore(self, prefill: Any, length: int, padded_delta: Any = None) -> None:
        layers = getattr(prefill, self.cache_arg).layers
        if length + 20 > self.limit or len(layers) != len(self.kinds) or len(layers) != len(self.cache.layers):
            raise ValueError("unexpected Qwen3.5 cache layout or input length")
        self.offset.fill_(length)
        # 5.24 stores the multimodal offset on the model.
        # Read it immediately after each prefill while holding the locator lock.
        if padded_delta is None:
            source = self.core if self.cache_arg == "cache" else prefill
            delta = source.rope_deltas
        else:
            delta = padded_delta
        self.delta.copy_(delta.reshape(-1))
        for j, (kind, src, dst) in enumerate(zip(self.kinds, layers, self.cache.layers)):
            if kind == "linear_attention":
                conv, recurrent = src.conv_states[0], src.recurrent_states[0]
                if not dst.is_conv_states_initialized[0]:
                    self.cache.update_conv_state(conv, j, conv_kernel_size=conv.shape[-1])
                    self.cache.update_recurrent_state(recurrent, j)
                else:
                    dst.conv_states[0].copy_(conv)
                    dst.recurrent_states[0].copy_(recurrent)
            elif kind == "full_attention":
                # Discard only the known left padding from the language prefill graph.
                n = src.keys.shape[-2]
                if n < length or (n != length and padded_delta is None) or src.values.shape[-2] != n:
                    raise ValueError("unexpected Holo key/value length")
                keys, values = src.keys[:, :, -length:, :], src.values[:, :, -length:, :]
                if not dst.is_initialized:
                    self.cache.update(keys, values, j)
                else:
                    dst.keys[:, :, :length, :].copy_(keys)
                    dst.values[:, :, :length, :].copy_(values)
                    dst.cumulative_length.fill_(length)
            else:
                raise ValueError(f"unexpected Qwen3.5 layer {kind!r}")

    def _forward(self) -> Any:
        torch = self.torch
        pos = self.offset + self.delta
        positions = torch.cat([self.offset, pos, pos, pos]).view(4, 1, 1)
        # Mask every unused static slot, including the tail of a longer prior request.
        mask = (self.slots <= self.offset).view(1, 1, 1, -1)
        state = self.llm(
            input_ids=self.arg, position_ids=positions,
            attention_mask={"full_attention": mask, "linear_attention": None},
            use_cache=True, return_dict=True, **{self.cache_arg: self.cache},
        )
        self.offset.add_(1)
        return torch.nn.functional.linear(state.last_hidden_state[:, -1, :], self.weight)[0]

    def _capture(self) -> None:
        cuda = self.torch.cuda
        self.arg.fill_(self.tokens.digits[1])
        stream = cuda.Stream()
        stream.wait_stream(cuda.current_stream())
        with cuda.stream(stream):
            for _ in range(3):
                self._forward()
        cuda.current_stream().wait_stream(stream)
        graph = cuda.CUDAGraph()
        with cuda.graph(graph, stream=stream):
            self.output = self._forward()
        self.graph = graph

    def _step(self, token: int) -> Any:
        self.arg.fill_(token)
        self.graph.replay()
        return self.output

    def locate(self, prefill: Any, length: int, padded_delta: Any = None) -> tuple[int, int] | None:
        if self.graph is None:
            self._restore(prefill, length, padded_delta)
            self._capture()
        self._restore(prefill, length, padded_delta)
        logits = None
        if padded_delta is not None:
            # The literal opening of the JSON object is already in this prefill.
            logits = self.torch.nn.functional.linear(prefill.last_hidden_state[:, -1, :], self.weight)[0]
        return self.tokens.decode(self._step, after_prefix=logits)


class HoloLocator:
    """Load local weights on demand. Pass adapter_dir="" to ignore OPENSKYDIVE_HOLO_ADAPTER."""

    def __init__(
        self, model_dir: str, *, use_graph: bool = True, offload_embeddings: bool = False,
        prefill_graph: bool = False, image_max_pixels: int = 1_048_576,
        adapter_dir: str | Path | None = None, load_in_4bit: bool = False,
        on_stage: Callable[[str], None] | None = None,
    ) -> None:
        self.path = Path(model_dir).expanduser()
        self._on_stage = on_stage
        if adapter_dir is None:
            adapter_dir = os.environ.get("OPENSKYDIVE_HOLO_ADAPTER", "").strip()
        self.adapter_dir = Path(adapter_dir).expanduser() if adapter_dir else None
        if load_in_4bit and (self.adapter_dir is not None or offload_embeddings or prefill_graph):
            raise ValueError("Holo NF4 requires a standalone checkpoint without adapter, embedding offload or prefill graph")
        self.load_in_4bit = load_in_4bit
        self.use_graph = use_graph and not load_in_4bit
        self.image_max_pixels = max(65536, int(image_max_pixels))
        self.offload_embeddings = offload_embeddings
        self.prefill_graph = prefill_graph
        self.last_prefill_graph = False
        self._prompts: Any = None
        self._lock = Lock()
        self._model: Any = None
        self._processor: Any = None
        self._graph: _Graph | None = None
        self._host_embedding: Any = None
        self._limit = 1600
        self.last_decoder: str | None = None

    @property
    def embeddings_offloaded(self) -> bool:
        """True while the loaded graph uses a host-resident vocabulary."""
        return self._host_embedding is not None

    @staticmethod
    def _install_prompt_embeddings(model: Any, graph: _Graph) -> Any:
        from .holo_embeddings import PromptEmbeddings

        original = model.get_input_embeddings()
        if original.weight is not model.lm_head.weight or model.lm_head.bias is not None:
            raise ValueError("expected tied Holo embeddings and a bias-free output head")
        syntax = graph.tokens.digits + [token for part in graph.tokens.parts for token in part]
        cache = PromptEmbeddings(original.weight, syntax, graph.limit)
        model.model.language_model.set_input_embeddings(cache)
        return original

    def _restore_embeddings(self) -> None:
        """Unrestricted generation needs the full vocabulary and a matching output head."""
        if self._host_embedding is not None:
            # A captured graph would still point to the old cache buffers.
            self._graph = None
            embedding = self._host_embedding.to("cuda")
            self._model.model.language_model.set_input_embeddings(embedding)
            self._model.lm_head.weight = embedding.weight
            self._host_embedding = None

    def preload(self) -> None:
        """Initialize the locator without capturing a screen or running inference."""
        with self._lock:
            self._load()

    def _stage(self, name: str) -> None:
        if self._on_stage:
            self._on_stage(name)

    def _load(self) -> None:
        if self._model is not None:
            return
        if not self.path.is_dir() or not (self.path / "config.json").is_file():
            raise ValueError("local://holo requires a local Holo-3.1 checkpoint directory")
        self._stage("torch")
        import torch

        self._stage("transformers")
        import transformers
        from transformers import AutoProcessor

        # Transformers resolves model classes lazily, including their native dependencies.
        self._stage("qwen")
        from transformers import Qwen3_5ForConditionalGeneration

        self._stage("cuda")
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("local://holo requires CUDA with bfloat16 support")
        self._stage("processor")
        processor = AutoProcessor.from_pretrained(self.path, local_files_only=True, trust_remote_code=False)
        configure_image_pixels(processor, self.image_max_pixels)
        placement = {}
        if self.load_in_4bit:
            self._stage("quantization")
            from transformers import BitsAndBytesConfig

            placement = {
                "device_map": {"": 0},
                "quantization_config": BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
                ),
            }
        self._stage("weights")
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            self.path, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True,
            trust_remote_code=False, use_safetensors=True, **placement,
        )
        self._stage("finalizing")
        if self.adapter_dir is not None:
            model = _merge_holo_adapter(model, self.adapter_dir)
        model.eval().requires_grad_(False)
        if self.load_in_4bit:
            if not getattr(model, "is_loaded_in_4bit", False) or any(
                p.device.type != "cuda" for p in model.parameters()
            ):
                raise RuntimeError("Holo NF4 did not load entirely on CUDA")
            self._model, self._processor = model, processor
            torch.cuda.empty_cache()
            return
        # These tensor cache layouts are version-specific. Default to normal
        # generation on untested layouts.
        cache_arg = _cache_argument(transformers.__version__, torch.__version__)
        graph = host_embedding = None
        if self.use_graph and cache_arg is not None:
            try:
                graph = _Graph(torch, model, processor.tokenizer, self._limit, cache_arg=cache_arg)
                if self.offload_embeddings:
                    host_embedding = self._install_prompt_embeddings(model, graph)
            except (AttributeError, TypeError, ValueError, ImportError, RuntimeError) as exc:
                graph = None
                logger.warning("Holo graph not supported (%s), using generate", type(exc).__name__)
        if host_embedding is None:
            model.to("cuda")
        else:
            # Leave the tied output head and original embedding on the CPU.
            model.model.to("cuda")
        if graph is not None and self.prefill_graph and model.config.text_config.hidden_size == 1024:
            from .holo_prefill import PromptGraphs

            self._prompts = PromptGraphs(model, graph.tokens.parts[0])
        self._graph, self._host_embedding = graph, host_embedding
        self._model, self._processor = model, processor

    def locate(self, image: Image.Image, target: str) -> tuple[int, int] | None:
        """Return an integer normalized point in [0, 1000), or None for invalid output."""
        if not target.strip() or len(target) > 1024:
            return None
        # A decoder owns mutable KV and recurrent state. Never share it across
        # simultaneous requests, including when a caller has timed out.
        if not self._lock.acquire(blocking=False):
            return None
        try:
            self._load()
            import torch

            try:
                with torch.inference_mode():
                    return self._predict(torch, image, target)
            finally:
                if self.load_in_4bit:
                    # Let the separate action model reuse temporary inference buffers.
                    torch.cuda.empty_cache()
        finally:
            self._lock.release()

    def _predict(self, torch: Any, image: Image.Image, target: str) -> tuple[int, int] | None:
        self.last_decoder = None
        self.last_prefill_graph = False
        messages = [{"role": "user", "content": [
            {"type": "image", "image": image.convert("RGB")},
            {"type": "text", "text": location_prompt(target)},
        ]}]
        inputs = self._processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, enable_thinking=False,
            return_dict=True, return_tensors="pt",
        )
        length = inputs["input_ids"].shape[1]
        if inputs["image_grid_thw"].shape[0] != 1 or not inputs["attention_mask"].all():
            return None
        enc = {k: v.to("cuda", dtype=torch.bfloat16 if v.is_floating_point() else v.dtype) for k, v in inputs.items()}
        if self._graph is not None and length + 20 <= self._limit:
            try:
                if self._host_embedding is not None:
                    self._model.get_input_embeddings().prepare(inputs["input_ids"])
                padded = None
                if self._prompts is not None:
                    try:
                        padded = self._prompts.prefill(inputs, enc)
                    except (RuntimeError, AttributeError, TypeError, ValueError, IndexError) as exc:
                        self._prompts = None
                        logger.warning("Holo prefill graph failed (%s), using standard prefill", type(exc).__name__)
                if padded is None:
                    prefill = self._model.model(**enc, use_cache=True, return_dict=True)
                    cache_length, delta = length, None
                else:
                    prefill, cache_length, delta = padded
                    del padded
                    self.last_prefill_graph = True
                try:
                    point = self._graph.locate(prefill, cache_length, delta)
                finally:
                    del prefill
                self.last_decoder = "graph"
                return point
            except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
                self._graph = None
                logger.warning("Holo graph failed (%s), using generate", type(exc).__name__)
        if self._graph is None or self._host_embedding is not None:
            self._prompts = None
        self.last_prefill_graph = False
        self._restore_embeddings()
        tok = self._processor.tokenizer
        out = self._model.generate(
            **enc, max_new_tokens=24, do_sample=False, use_cache=True,
            eos_token_id=_generation_end_ids(self._model, tok), pad_token_id=tok.pad_token_id,
        )
        # Even after a graph failure, generate starts from the original unprefixed input.
        raw = tok.decode(out[0, length:], skip_special_tokens=True)
        self.last_decoder = "generate"
        return parse_location(raw)
