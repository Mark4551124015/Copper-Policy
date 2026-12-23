from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional


@dataclass
class SemanticMoTPreset:
    name: str
    approx_params_m: int
    hidden_dim: int
    action_hidden_dim: int
    num_layers: int
    num_heads: int
    head_dim: int
    mlp_ratio: float
    num_register_tokens: int
    action_mlp_ratio: Optional[float] = None


PRESET_REGISTRY: Dict[str, SemanticMoTPreset] = {
    "good_params": SemanticMoTPreset(
        "good_params",
        940 + 860,
        1280,  # video hidden width
        1280,  # action_hidden_dim
        30,    # num_layers
        10,    # num_heads
        128,   # head_dim
        14336.0 / 3072.0,  # WAN-5B FFN ratio
        4,
        action_mlp_ratio=4.0,
    ),
}


__all__ = ["SemanticMoTPreset", "PRESET_REGISTRY"]
