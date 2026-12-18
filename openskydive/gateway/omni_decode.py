"""Optional single-token CUDA graph for a wide Qwen2.5-Omni Thinker.

The runtime lock serializes all access. The graph owns a fixed scratch buffer,
never the session KV. Prefill, long sequences and stateful turns remain eager.
"""

from __future__ import annotations

from typing import Any


class DecodeGraph:
    def __init__(self, torch: Any, model: Any, cache: Any, *, capacity: int = 2048) -> None:
        self.capacity = capacity
        self.language = model.model
        self.head = model.lm_head
        cfg = self.language.config
        if (cfg._attn_implementation != "sdpa" or set(cfg.layer_types) != {"full_attention"}
                or len(cache.layers) != len(cfg.layer_types) or self.language.training):
            raise ValueError("Expected full-attention SDPA in evaluation mode")
        sample = cache.layers[0].keys
        if sample.ndim != 4 or sample.shape[0] != 1 or not sample.is_cuda:
            raise ValueError("Expected a single CUDA sequence")
        self.slots = torch.arange(self.capacity, device=sample.device)
        self.offset = self.slots.new_zeros(1)
        self.position = self.slots.new_zeros(1)
        self.token = self.slots.new_zeros(1, 1)
        self.kv = sample.new_zeros((len(cache.layers), 2, 1, sample.shape[1], self.capacity, sample.shape[3]))
        stream = torch.cuda.Stream(device=sample.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._forward()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.result = self._forward()

    def update(self, key: Any, value: Any, layer_idx: int, *args: Any, **kwargs: Any) -> tuple[Any, Any]:
        """Cache interface used by each attention layer during graph capture."""
        keys, values = self.kv[layer_idx].unbind(0)
        keys.index_copy_(2, self.offset, key)
        values.index_copy_(2, self.offset, value)
        return keys, values

    def _forward(self) -> Any:
        mask = (self.slots <= self.offset).view(1, 1, 1, -1)
        output = self.language(
            input_ids=self.token, position_ids=self.position.expand(3, 1, 1),
            attention_mask={"full_attention": mask}, past_key_values=self,
            use_cache=True, return_dict=True,
        )
        self.position.add_(1)
        self.offset.add_(1)
        return self.head(output.last_hidden_state[:, -1]).argmax(dim=-1, keepdim=True)

    def restore(self, cache: Any, position: int, budget: int) -> bool:
        length = int(cache.get_seq_length())
        if length + budget > self.capacity or len(cache.layers) != len(self.kv):
            return False
        for index, layer in enumerate(cache.layers):
            self.kv[index, 0, :, :, :length].copy_(layer.keys)
            self.kv[index, 1, :, :, :length].copy_(layer.values)
        self.offset.fill_(length)
        self.position.fill_(position)
        return True

    def step(self, token: Any) -> Any:
        self.token.copy_(token)
        self.graph.replay()
        return self.result

    def clear(self) -> None:
        self.kv.zero_()
        self.token.zero_()
        self.result.zero_()
        self.offset.zero_()
        self.position.zero_()

    def verify(self, torch: Any, model: Any, cache: Any, token: Any) -> None:
        """Check positions, padding mask, and subsequent cache updates against eager execution."""
        position = int(cache.get_seq_length())
        if not self.restore(cache, position, 3):
            raise ValueError("System prompt exceeds graph capacity")
        for _ in range(3):
            actual = self.step(token)
            output = model(
                input_ids=token, past_key_values=cache, use_cache=True,
                attention_mask=torch.ones((1, position + 1), dtype=torch.long, device=token.device),
                position_ids=torch.full((3, 1, 1), position, dtype=torch.long, device=token.device),
            )
            token = output.logits[:, -1].argmax(dim=-1, keepdim=True)
            if not torch.equal(actual, token):
                raise ValueError("CUDA graph and eager token mismatch")
            position += 1
        self.clear()
