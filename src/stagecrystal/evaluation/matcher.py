"""Target-indexed geometric matching, with no composition screening dependency."""
from functools import lru_cache, partial
import itertools
import json
from pathlib import Path

from ase import Atoms
from ase.geometry import minkowski_reduce
from ase.io.trajectory import Trajectory
import numpy as np
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.io.ase import AseAtomsAdaptor

from ..runtime import parallel_map


def clearance(atoms, cutoff=None):
    """Shortest periodic separation (capped at cutoff when given), including self-images."""
    cell = np.asarray(minkowski_reduce(atoms.cell)[0], dtype=float)
    shortest = float(np.linalg.norm(cell, axis=1).min())
    best = shortest if cutoff is None else min(shortest, float(cutoff))
    if len(atoms) <= 1 or best <= 0:
        return best
    inv = np.linalg.inv(cell)
    i, j = np.triu_indices(len(atoms), 1)
    delta = (atoms.positions[i] - atoms.positions[j]) @ inv
    delta -= np.rint(delta)
    # Any vector shorter than best has |fractional component k| <= best * ||inv[:,k]||.
    bounds = np.floor(0.5 + best * np.linalg.norm(inv, axis=0) + 1e-10).astype(int)
    d2 = best * best
    for shift in itertools.product(*(range(-b, b + 1) for b in bounds)):
        vec = (delta + shift) @ cell
        cur = float(np.einsum("ij,ij->i", vec, vec).min())
        if cur < d2:
            d2 = cur
            if d2 <= 1e-8:
                break
    return float(np.sqrt(d2))


@lru_cache
def matcher(ltol, stol, angle_tol, allow_subset):
    return StructureMatcher(ltol=ltol, stol=stol, angle_tol=angle_tol, allow_subset=allow_subset)


def compare_one(atoms, reference, opts):
    if opts["allow_subset"] is not False:
        raise ValueError("geom_strict requires allow_subset=false")
    scores = {"geom_strict": None}
    if opts["include_legacy"]:
        scores["legacy"] = None
    if (atoms is None or not np.isfinite(atoms.cell.array).all()
            or not np.isfinite(atoms.positions).all() or atoms.cell.volume <= opts["min_vol"]):
        return None, scores
    cutoff = max(opts["min_dist"], opts["legacy_min_dist"]) if opts["include_legacy"] else opts["min_dist"]
    distance = clearance(atoms, cutoff=cutoff)
    if not np.array_equal(np.sort(atoms.numbers), np.sort(reference.numbers)):
        raise ValueError("Candidate and target compositions differ")
    for name in scores:
        legacy = name == "legacy"
        if distance < opts["legacy_min_dist" if legacy else "min_dist"]:
            continue
        engine = matcher(opts["ltol"], opts["stol"], opts["angle_tol"], legacy)
        result = engine.get_rms_dist(AseAtomsAdaptor.get_structure(atoms),
                                     AseAtomsAdaptor.get_structure(reference))
        if result is not None:
            scores[name] = float(result[0])
    return distance, scores


def generated(z, p, x):
    z = z[z > 0]
    if (not len(z) or not np.isfinite(p).all() or p.min() <= 0 or p[3:].max() >= 180
            or not np.isfinite(x[:len(z)]).all()):
        return None
    try:
        with np.errstate(invalid="raise", divide="raise", over="raise"):
            return Atoms(numbers=z, scaled_positions=x[:len(z)], cell=p.astype(float), pbc=True)
    except (AssertionError, ValueError, FloatingPointError):
        return None


def _worker(row, opts):
    ref, z, cells, coords = row
    return [compare_one(generated(z, p, x), ref, opts) for p, x in zip(cells, coords)]


def _references(directory, split):
    if split == "test":
        with Trajectory(str(directory / "test_ref.traj")) as tr:
            return list(tr), np.arange(len(tr))
    if split != "val":
        raise ValueError("Expected test or val split")
    with np.load(directory / "val.npz") as data:
        z, x, p, ptr = (data[k] for k in ("Z", "coords", "prop", "ptr"))
    refs = [Atoms(numbers=z[i:j], scaled_positions=x[i:j], cell=cell, pbc=True)
            for i, j, cell in zip(ptr, ptr[1:], p)]
    return refs, np.load(directory / "diag.npy")


def metrics(distances):
    hit = np.isfinite(distances).any(axis=1)
    return dict(N=len(hit), matches=int(hit.sum()), MR=float(hit.mean()),
                RMSE=float(np.nanmin(distances[hit], axis=1).mean()) if hit.any() else None)


def output_dir(cfg):
    g = cfg["generation"]
    return Path(g["output_dir"]) / g["split"] / g["protocol"] / g["mode"]


def evaluate(cfg, directory=None):
    g, opts = cfg["generation"], cfg["evaluation"]
    out = output_dir(cfg) if directory is None else Path(directory)
    refs, expected = _references(Path(cfg["data"]["dir"]), g["split"])
    with np.load(out / "candidates.npz") as data:
        ids, z, p, x = (data[k] for k in ("ids", "Z", "prop", "coords"))
    if not np.array_equal(ids, expected) or len(z) != len(ids):
        raise ValueError("Candidate IDs do not match the reference split")
    expected_k = g["protocols"][g["protocol"]]["K"]
    if (p.shape != (expected_k, len(ids), 6) or x.shape != (expected_k, *z.shape, 3)
            or not len(p)):
        raise ValueError("Invalid attempt or target dimension")
    rows = [(refs[tid], z[i], p[:, i], x[:, i]) for i, tid in enumerate(ids)]
    results = parallel_map(partial(_worker, opts=opts), rows, cfg["runtime"])
    md = np.array([[d for d, _ in row] for row in results], dtype=float)
    report = dict(candidate_count=md.size, K=len(p), valid_rate=float((md >= opts["min_dist"]).mean()),
                  evaluation=opts, split=g["split"], protocol=g["protocol"], mode=g["mode"])
    for name in results[0][0][1]:
        errors = np.array([[scores[name] for _, scores in row] for row in results], dtype=float)
        report[name] = metrics(errors)
    (out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(report, flush=True)
    return report
