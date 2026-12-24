"""Model construction and strictly checked weight imports."""
from pathlib import Path

import torch

from .composition import CompositionDecoder
from .coord_lm import SATGPT
from .lattice import Transformer
from .lattice_flow import LatFlowModel

_WEIGHT_KEYS = ("state_dict", "weights", "raw", "model_state", "prop_model_state")
_WRAPPER_PREFIXES = ("module.", "_orig_mod.", "model.")


def build_composition(cfg):
    return CompositionDecoder(**cfg["composition"])


def build_lattice(cfg):
    params = dict(cfg["lattice"])
    kind = params.pop("type", "regression")
    if kind == "regression":
        return Transformer(**params)
    if kind == "flow":
        return LatFlowModel(**params)
    raise ValueError(f"Unknown lattice.type: {kind!r}")


def build_coord(cfg):
    return SATGPT(**cfg["coord"])


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def extract_state_dict(path):
    """Load a checkpoint file and return a clean, prefix-stripped state dictionary."""
    source = path if hasattr(path, "read") else Path(path)
    weights = torch.load(source, map_location="cpu", weights_only=True)
    for key in _WEIGHT_KEYS:
        if key in weights:
            weights = weights[key]
            break
    while weights:
        prefix = next(
            (p for p in _WRAPPER_PREFIXES if all(k.startswith(p) for k in weights)),
            None,
        )
        if not prefix:
            break
        weights = {k.removeprefix(prefix): v for k, v in weights.items()}
    return weights


def load_checkpoint_weights(model, path):
    return model.load_state_dict(extract_state_dict(path), strict=True)


def load_flow_stats(path):
    """Load standardization statistics (v_mean, v_std) from a flow-matching checkpoint."""
    source = path if hasattr(path, "read") else Path(path)
    payload = torch.load(source, map_location="cpu", weights_only=True)
    if "v_mean" not in payload or "v_std" not in payload:
        raise KeyError(f"Flow checkpoint {path} must contain 'v_mean' and 'v_std'")
    return payload["v_mean"].float(), payload["v_std"].float()
