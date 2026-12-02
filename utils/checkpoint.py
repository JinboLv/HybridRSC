"""Strict loading of HybridRSC T/S/M/L weights and their run metadata."""
from collections.abc import Mapping
from pathlib import Path
import re

import torch

from models import HybridRSC, VARIANTS


_VARIANT_BY_WIDTH = {dim: name for name, (dim, _) in VARIANTS.items()}
_UNSUPPORTED = (
    "Expected a HybridRSC T/S/M/L checkpoint from gated-attn-v1/ or a matching "
    "state dictionary. For controls and baselines, use the Hugging Face inference tools."
)


def load_checkpoint(checkpoint, device="cpu"):
    """Return the model and provenance without unrestricted pickle loading."""
    path = Path(checkpoint)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, Mapping):
        raise ValueError(_UNSUPPORTED)
    state = payload.get("model", payload)
    if not isinstance(state, Mapping):
        raise ValueError(_UNSUPPORTED)
    stem = state.get("backbone.patch_embed.conv_down.3.weight")
    if not torch.is_tensor(stem) or stem.ndim != 4 or stem.shape[0] not in _VARIANT_BY_WIDTH:
        raise ValueError(_UNSUPPORTED)

    variant = _VARIANT_BY_WIDTH[stem.shape[0]]
    model = HybridRSC(variant)
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as error:
        raise ValueError(f"Weights do not match HybridRSC-{variant}. {_UNSUPPORTED}") from error

    # Published weights store the seed in the filename. Local training embeds it.
    seed = payload.get("seed")
    source = "checkpoint" if seed is not None else None
    if seed is None:
        pattern = rf"hybridrsc_{variant.lower()}_rscd_bs256_seed(\d+)_ep\d+\.pt"
        match = re.fullmatch(pattern, path.name)
        if match:
            seed, source = int(match[1]), "filename"
    metadata = {
        "variant": variant, "checkpoint": path.name, "epoch": payload.get("epoch"),
        "seed": seed, "seed_source": source,
    }
    return model.to(device).eval(), metadata


def load_model(checkpoint, device="cpu"):
    """Load a released checkpoint or a plain state dictionary strictly."""
    model, _ = load_checkpoint(checkpoint, device)
    return model
