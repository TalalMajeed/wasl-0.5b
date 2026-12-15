"""Two damped applications of selected Qwen2 layers, with one KV write per token."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field

import torch
from transformers import cache_utils


@dataclass
class LayerLoopTrace:
    looped_layers: list[int] = field(default_factory=list)
    cached_decode_layers: int = 0
    looped_decode_layers: int = 0


def _decode_substeps(original, hidden, kwargs, cache_layer, damping: float):
    # DynamicLayer.update concatenates into new tensors. The references below
    # retain the old prefix without a copy, so both substeps see the same history.
    previous = cache_layer.keys, cache_layer.values
    first = original(hidden, **kwargs)
    committed = cache_layer.keys, cache_layer.values
    midpoint = torch.lerp(hidden, first, damping)
    cache_layer.keys, cache_layer.values = previous
    try:
        second = original(midpoint, **kwargs)
    finally:
        cache_layer.keys, cache_layer.values = committed
    return torch.lerp(midpoint, second, damping)


def _loop_forward(original, index: int, damping: float, trace: LayerLoopTrace, include_decode: bool, training: bool):
    def forward(hidden_states, **kwargs):
        cache = kwargs.get("past_key_values")
        if training and (cache is not None or kwargs.get("use_cache")):
            raise ValueError("Layer loop training requires a cache-free causal forward")
        has_history = cache is not None and cache.get_seq_length(index) > 0
        if has_history and include_decode and hidden_states.shape[1] == 1:
            if (type(cache) is not cache_utils.DynamicCache
                    or not hasattr(cache_utils, "DynamicLayer")
                    or type(cache.layers[index]) is not cache_utils.DynamicLayer
                    or cache.offloading):
                raise ValueError("Decode looping requires a full, device-resident DynamicCache")
            trace.looped_decode_layers += 1
            return _decode_substeps(original, hidden_states, kwargs, cache.layers[index], damping)
        if has_history:
            trace.cached_decode_layers += 1
            return original(hidden_states, **kwargs)
        if hidden_states.shape[1] < 2:
            return original(hidden_states, **kwargs)

        # The first substep writes the normal KV entry for this prompt.
        # The second recomputes attention over the same prompt without writing
        # to that cache. Both decode modes use the first-pass prompt entries.
        first = original(hidden_states, **kwargs)
        midpoint = torch.lerp(hidden_states, first, damping)
        second = original(midpoint, **{**kwargs, "past_key_values": None, "use_cache": False})
        trace.looped_layers.append(index)
        return torch.lerp(midpoint, second, damping)
    return forward


@contextmanager
def loop_qwen2_layers(model, layer_indices=None, damping: float = 0.5, *, include_decode=False, training=False):
    """Loop selected Qwen2 layers during cache-free training or generation."""
    if model.config.model_type != "qwen2" or model.training != training or (training and include_decode):
        raise ValueError("Expected Qwen2 in the specified mode, with cached decode restricted to evaluation")
    if not 0 < damping <= 1:
        raise ValueError("Damping must be in (0, 1]")
    layers = model.model.layers
    middle = len(layers) // 2
    indices = tuple(range(middle - 2, middle + 2) if layer_indices is None else layer_indices)
    if len(indices) != 4 or len(set(indices)) != 4 or any(i < 0 or i >= len(layers) for i in indices):
        raise ValueError("Expected four distinct, valid layer indices")
    trace = LayerLoopTrace()
    originals = [(i, layers[i].forward, vars(layers[i]).get("forward")) for i in indices]
    try:
        for index, forward, _ in originals:
            layers[index].forward = _loop_forward(forward, index, damping, trace, include_decode, training)
        yield trace
    finally:
        for index, _, instance_forward in originals:
            if instance_forward is None:
                del layers[index].forward
            else:
                layers[index].forward = instance_forward


def loop_qwen2_prefill(model, layer_indices=None, damping: float = 0.5):
    """The original prefill-only experiment."""
    return loop_qwen2_layers(model, layer_indices, damping)
