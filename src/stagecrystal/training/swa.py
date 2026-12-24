"""Zero-retraining FP64 stochastic weight averaging (SWA) across saved checkpoints."""
from pathlib import Path

import torch

from ..models.factory import extract_state_dict


def average_checkpoints(paths, output_path=None):
    """Equally average floating-point weights from multiple checkpoints in FP64.

    Parameters
    ----------
    paths : sequence of str or Path
        Checkpoint paths to average (e.g., coordinate epochs 100, 140, and 170).
    output_path : str or Path, optional
        If provided, atomically writes the averaged state dictionary to this path.

    Returns
    -------
    dict[str, torch.Tensor]
        Averaged model state dictionary preserving original tensor dtypes.
    """
    paths = [Path(p) for p in paths]
    if len(paths) < 2:
        raise ValueError("Provide at least two checkpoints to average")

    state_dicts = [extract_state_dict(p) for p in paths]
    ref_keys = set(state_dicts[0].keys())
    for path, sd in zip(paths[1:], state_dicts[1:]):
        if set(sd.keys()) != ref_keys:
            raise ValueError(f"State dictionary keys in {path} do not match {paths[0]}")

    averaged = {}
    n = float(len(state_dicts))
    for key, ref_tensor in state_dicts[0].items():
        if ref_tensor.is_floating_point():
            acc = torch.zeros_like(ref_tensor, dtype=torch.float64)
            for sd in state_dicts:
                if sd[key].shape != ref_tensor.shape:
                    raise ValueError(f"Shape mismatch for parameter {key}")
                acc.add_(sd[key].to(torch.float64))
            averaged[key] = (acc / n).to(ref_tensor.dtype)
        else:
            averaged[key] = ref_tensor.clone()

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(out.suffix + ".tmp")
        torch.save(
            dict(
                state_dict=averaged,
                swa_sources=[str(p) for p in paths],
                swa_count=len(paths),
            ),
            tmp,
        )
        tmp.replace(out)

    return averaged
