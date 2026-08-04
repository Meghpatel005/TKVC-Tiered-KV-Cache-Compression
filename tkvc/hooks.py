"""Compatibility helpers for KV cache interception.

The wrapper path is `TieredKVCompressor.enable()` / `TieredKVCompressor.disable()`.
These helpers exist so older code that imports `register_hooks` and
`unregister_hooks` still works.
"""

from __future__ import annotations

from typing import Any, List

import torch.nn as nn


def register_hooks(model: nn.Module, tkvc: Any) -> List[int]:
    tkvc.enable()
    setattr(model, "_tkvc_instance", tkvc)
    return []


def unregister_hooks(model: nn.Module) -> None:
    tkvc = getattr(model, "_tkvc_instance", None)
    if tkvc is not None:
        tkvc.disable()
        try:
            delattr(model, "_tkvc_instance")
        except Exception:
            pass


def find_attention_layers(model: nn.Module) -> List[nn.Module]:
    layers = []
    for _, module in model.named_modules():
        if hasattr(module, "q_proj") and hasattr(module, "k_proj") and hasattr(module, "v_proj"):
            layers.append(module)
    return layers


class KVCacheInterceptor:
    def __init__(self, model: nn.Module, tkvc: Any):
        self.model = model
        self.tkvc = tkvc

    def __enter__(self):
        register_hooks(self.model, self.tkvc)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        unregister_hooks(self.model)
        return False

    def get_stats(self):
        return self.tkvc.get_stats()
