"""Strict loading of released HybridRSC model weights."""
from pathlib import Path

import torch

from models import HybridRSC, VARIANTS


def _load_payload(checkpoint):
    path = Path(checkpoint)
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        return torch.load(path, map_location="cpu", weights_only=False)


def load_model(checkpoint, device="cpu"):
    """Load a released checkpoint or a plain state dictionary strictly."""
    payload = _load_payload(checkpoint)
    state = payload.get("model", payload) if isinstance(payload, dict) else payload
    width = state["backbone.patch_embed.conv_down.3.weight"].shape[0]
    variants = {dim: name for name, (dim, _) in VARIANTS.items()}
    if width not in variants:
        raise ValueError(f"Unsupported HybridRSC base width: {width}")
    model = HybridRSC(variants[width])
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()
