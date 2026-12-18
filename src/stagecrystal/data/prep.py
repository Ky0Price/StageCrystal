"""Prepare single-origin training arrays and composition-only test inputs."""
import csv
from functools import partial
from pathlib import Path
import re

from ase import Atoms
from ase.io.trajectory import Trajectory
import numpy as np
from pymatgen.core import Composition, Structure
import spglib

from ..config import save_config
from ..runtime import parallel_map
from .esg.ats2graph import build_permutations
from .esg.ats2txt import anchored_coordinates


def reduce_cell(raw, opts):
    def valid_basis(cell):
        u = cell @ np.linalg.inv(raw.lattice.matrix)
        return (np.allclose(u, u.round(), atol=opts["basis_atol"], rtol=0)
                and abs(round(np.linalg.det(u.round()))) == 1)

    def valid_angles(cell, tol):
        angles = np.asarray(cell.lattice.angles)
        return angles.min() >= 60 - tol and angles.max() <= 120 + tol

    try:
        reduced = raw.get_reduced_structure("niggli")
        redo = not (valid_angles(reduced, opts["angle_retry_atol"]) and valid_basis(reduced.lattice.matrix))
    except (ValueError, RuntimeError, np.linalg.LinAlgError):
        redo = True
    if redo:
        basis = spglib.niggli_reduce(raw.lattice.matrix, eps=opts["niggli_eps"])
        if basis is None or not valid_basis(basis):
            raise ValueError("No unimodular Niggli transformation")
        reduced = Structure(basis, raw.species, raw.cart_coords,
                            coords_are_cartesian=True, to_unit_cell=True)
    if (len(raw) != len(reduced) or abs(reduced.volume / raw.volume - 1) >= opts["volume_rtol"]
            or not valid_angles(reduced, opts["angle_atol"])):
        raise ValueError("Niggli reduction failed volume, count or angle checks")
    p = np.array(reduced.lattice.parameters)
    p[3:] = p[3:].clip(60, 120)
    return reduced, p


def _parse_property(row, col):
    if not col:
        return None
    raw = row.get(col)
    if raw is None or str(raw).strip() == "":
        return None
    val = float(raw)
    if not np.isfinite(val):
        return None
    return val


def process(row, split, opts):
    try:
        cif = row["cif"]
        raw = Structure.from_str(cif, fmt="cif", primitive=False)
        formula = re.search(r"_chemical_formula_sum\s+([^\n]+)", cif)
        if formula and Composition(formula[1].strip(" '\"\r")) != raw.composition:
            raise ValueError("CIF formula and expanded sites disagree")
        if not raw.is_ordered or not 1 <= len(raw) <= opts["max_atoms"]:
            raise ValueError("Disordered sites or invalid atom count")
        cell, p = reduce_cell(raw, opts)
        sorted_z = np.sort(raw.atomic_numbers)
        cond_val = _parse_property(row, opts.get("property_column"))
        if split == "test":
            ref = Atoms(numbers=raw.atomic_numbers, scaled_positions=raw.frac_coords,
                        cell=raw.lattice.parameters, pbc=True)
            return sorted_z, p, ref, cond_val
        z, x = np.array(cell.atomic_numbers), cell.frac_coords % 1
        atoms = Atoms(numbers=z, scaled_positions=x, cell=p, pbc=True)
        perms, _ = build_permutations(atoms, opts["voronoi_tols"], opts["symprec"])
        perm, = perms
        if sorted(perm) != list(range(len(z))) or not np.array_equal(z[perm], sorted_z):
            raise ValueError("Invalid ESG permutation")
        return z[perm], p, anchored_coordinates(x, perm, opts["wrap_atol"]), cond_val
    except Exception as exc:
        raise ValueError(f"{split} material {row.get('material_id')}: {exc}") from exc


def stratified(n, edges, size, seed):
    if n.max() > edges[-1] or np.any(np.diff(edges) <= 0):
        raise ValueError("Invalid size strata")
    groups = np.searchsorted(edges, n)
    size = min(size, len(n))
    quota = np.bincount(groups) * size / len(n)
    counts = np.floor(quota).astype(int)
    counts[np.argsort(counts - quota, kind="stable")[:size-counts.sum()]] += 1
    rng = np.random.default_rng(seed)
    return np.sort(np.concatenate([rng.choice(np.flatnonzero(groups == i), k, replace=False)
                                   for i, k in enumerate(counts)]))


def prep(cfg):
    opts = cfg["data"]
    out = Path(opts["dir"])
    save_config(cfg, out)
    prop_col = opts.get("property_column")
    require_prop = bool(opts.get("require_property", False))
    splits = opts.get("splits", ["train", "val", "test"])
    for split in splits:
        with (Path(opts["raw_dir"]) / f"{split}.csv").open(encoding="utf-8-sig", newline="") as f:
            records = list(csv.DictReader(f))
        if prop_col and require_prop and split != "test":
            records = [r for r in records if _parse_property(r, prop_col) is not None]
        fn = partial(process, split=split, opts=opts)
        z, p, x, c = zip(*parallel_map(fn, records, cfg["runtime"]))
        n = np.array(list(map(len, z)))
        ptr = np.r_[0, n.cumsum()]
        if split == "test":
            np.savez(out / "test_input.npz", Z=np.concatenate(z), ptr=ptr)
            with Trajectory(str(out / "test_ref.traj"), "w") as tr:
                for ref in x:
                    tr.write(ref)
        else:
            payload = dict(group=np.arange(len(z)+1), Z=np.concatenate(z),
                           prop=np.asarray(p), ptr=ptr, coords=np.concatenate(x))
            if prop_col:
                payload["cond"] = np.asarray([0.0 if v is None else v for v in c], dtype=np.float32)[:, None]
            np.savez(out / f"{split}.npz", **payload)
        if split == "val":
            ids = stratified(n, opts["bucket_edges"], opts["diag_size"], cfg["seed"])
            np.save(out / "diag.npy", ids)
        print(split, len(z), flush=True)
