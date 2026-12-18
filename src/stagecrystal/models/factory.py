"""Model construction and strictly checked weight imports."""
from pathlib import Path

import torch

from .composition import CompositionDecoder
from .coord_lm import SATGPT
from .lattice import Transformer


def build_composition(cfg):
    return CompositionDecoder(**cfg["composition"])


def build_lattice(cfg):
    return Transformer(**cfg["lattice"])


def build_coord(cfg):
    return SATGPT(**cfg["coord"])


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def load_checkpoint_weights(model, path):
    source = path if hasattr(path, "read") else Path(path)
    weights = torch.load(source, map_location="cpu", weights_only=True)
    for key in ("state_dict", "weights", "raw", "model_state", "prop_model_state"):
        if key in weights:
            weights = weights[key]
            break
    while weights:
        prefix = next((p for p in ("module.", "_orig_mod.", "model.")
                       if all(k.startswith(p) for k in weights)), None)
        if not prefix:
            break
        weights = {k.removeprefix(prefix): v for k, v in weights.items()}
    return model.load_state_dict(weights, strict=True)
