"""End-to-end three-stage property-conditioned crystal inverse design."""
from pathlib import Path

from ase import Atoms
from ase.io.trajectory import Trajectory
import numpy as np
import torch

from ..config import save_config
from ..models.composition import parse_composition_tokens
from ..models.factory import (
    build_composition, build_coord, build_lattice, load_checkpoint_weights,
)
from ..runtime import setup
from .decoder import Decoder


def _build_atoms(z_row, frac_row, cell_par, length):
    n = int(length)
    if n < 1:
        return None
    nums = z_row[:n]
    if np.any(nums <= 0) or np.any(~np.isfinite(cell_par)) or np.any(cell_par[:3] <= 0):
        return None
    if np.any(cell_par[3:] <= 0) or np.any(cell_par[3:] >= 180):
        return None
    try:
        atoms = Atoms(numbers=nums, scaled_positions=frac_row[:n], cell=cell_par, pbc=True)
        if not np.isfinite(atoms.cell.volume) or atoms.cell.volume <= 0:
            return None
        return atoms
    except Exception:
        return None


@torch.no_grad()
def generate_inverse(cfg):
    """Sample composition -> lattice -> fractional coordinates for a target property."""
    device, dtype = setup(cfg)
    g = cfg["inverse"]
    out = Path(g["output_dir"])
    save_config(cfg, out)

    comp_model = build_composition(cfg)
    lat_model = build_lattice(cfg)
    coord_model = build_coord(cfg)
    for model, key in ((comp_model, "composition_checkpoint"),
                       (lat_model, "lattice_checkpoint"),
                       (coord_model, "coord_checkpoint")):
        load_checkpoint_weights(model, g[key])
        model.eval().requires_grad_(False).to(device)

    total = int(g["num_samples"])
    batch_size = int(g["batch_size"])
    max_atoms = int(g.get("max_atoms", cfg["data"]["max_atoms"]))
    target_val = g["target_property"]
    if not isinstance(target_val, list):
        target_val = [float(target_val)]
    cond_vec = torch.tensor(target_val, device=device, dtype=torch.float32)

    all_z = np.zeros((total, max_atoms), dtype=np.int64)
    all_len = np.zeros((total,), dtype=np.int64)
    all_cell = np.zeros((total, 6), dtype=np.float32)
    all_coords = np.zeros((total, max_atoms, 3), dtype=np.float32)
    all_cond = np.repeat(cond_vec.cpu().numpy()[None, :], total, axis=0)

    seed = g.get("seed")
    if seed is not None:
        torch.manual_seed(int(seed))

    is_prefix = getattr(coord_model, "condition_mode", "cross_attn") == "prefix"
    lead_token = g.get("lead_token")
    written = 0
    traj_path = out / "generated.traj"
    with Trajectory(str(traj_path), "w") as traj:
        for b_idx, start in enumerate(range(0, total, batch_size)):
            end = min(total, start + batch_size)
            bs = end - start
            cond = cond_vec.unsqueeze(0).expand(bs, -1)

            tokens = comp_model.generate(
                batch_size=bs, cond=cond,
                temperature=float(g["composition_temperature"]),
                top_k=g["composition_top_k"],
                max_len=max_atoms,
            )
            z_gen, lengths = parse_composition_tokens(
                tokens, comp_model.BOS, comp_model.EOS, comp_model.PAD, max_atoms=max_atoms,
            )
            if z_gen.size(1) == 0:
                continue
            width = z_gen.size(1)
            cell_pred = lat_model(
                z_gen, cond=cond, lengths=lengths, temperature=float(g["lattice_sigma"]),
            )

            with torch.autocast(device.type, dtype=dtype, enabled=dtype != torch.float32,
                                cache_enabled=False):
                steps = 3 * width
                if is_prefix:
                    frac = coord_model.sample_prefix(
                        z_gen, cell_pred, steps=steps,
                        temperature=float(g["coord_temperature"]),
                        top_k=g["coord_top_k"], cond=cond, lengths=lengths,
                        lead_token=lead_token,
                    )
                else:
                    dec = Decoder(coord_model, z_gen, cell_pred, use_cuda_graph=False,
                                  cond=cond, lead_token=lead_token)
                    step_seed = (int(seed) + 1000 + b_idx) if seed is not None else int(
                        torch.randint(0, 2**31 - 1, (1,)).item()
                    )
                    frac = dec.sample(
                        z_gen, cell_pred, steps=steps,
                        temperature=float(g["coord_temperature"]),
                        top_k=g["coord_top_k"], seed=step_seed, pinned=False,
                        cond=cond, lead_token=lead_token,
                    )

            z_np = z_gen.cpu().numpy()
            len_np = lengths.cpu().numpy()
            cell_np = cell_pred.float().cpu().numpy()
            frac_np = frac.float().cpu().numpy()
            all_z[start:end, :width] = z_np
            all_len[start:end] = len_np
            all_cell[start:end] = cell_np
            all_coords[start:end, :width] = frac_np

            for i in range(bs):
                atoms = _build_atoms(z_np[i], frac_np[i], cell_np[i], len_np[i])
                if atoms is not None:
                    atoms.info["sample_index"] = start + i
                    atoms.info["target_property"] = target_val
                    traj.write(atoms)
                    written += 1

    np.savez(
        out / "candidates.npz",
        Z=all_z, lengths=all_len, prop=all_cell, coords=all_coords, cond=all_cond,
    )
    return dict(output_dir=str(out), requested=total, valid_traj=written, traj=str(traj_path))
