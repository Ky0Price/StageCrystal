"""Coordinate anchoring and optional legacy text/JSON exports."""
import numpy as np
from ase.geometry import permute_axes


def anchored_coordinates(frac_coords, permutation, wrap_atol):
    ordered = np.asarray(frac_coords)[permutation]
    coords = (ordered - ordered[0]) % 1
    coords[np.isclose(coords, 1, atol=wrap_atol, rtol=0)] = 0
    return coords


def write_txt(fd, ats, perm, direct=True, wrap=True):
    positions = ats.get_scaled_positions(wrap=wrap) if direct else ats.get_positions(wrap=wrap)
    for index in perm:
        xyz = (positions[index] - positions[perm[0]]) % 1
        fd.write("x y z {} {} {} {} ".format(*np.round(xyz, 2), ats[index].symbol))
    fd.write("L a b c alpha beta gamma {} {} {} {} {} {} L\n".format(*np.round(ats.cell.cellpar(), 1)))


def one_json(ats, perm, direct=True, wrap=True):
    positions = ats.get_scaled_positions(wrap=wrap)
    entry = {}
    for i, index in enumerate(perm):
        xyz = (positions[index] - positions[perm[0]]) % 1
        if not direct:
            xyz = xyz @ ats.cell.array
        entry[f"Ele{i}"] = ats[index].symbol
        entry.update({f"{axis}{i}": round(float(v), 2) for axis, v in zip("xyz", xyz)})
    names = ("a", "b", "c", "alpha", "beta", "gamma")
    entry.update(zip(names, np.round(ats.cell.cellpar(), 1).tolist()))
    return dict(entry, Endpoint="L")


def write_json(ats, perms, direct=True, wrap=True, sym=None):
    """Retain axis variants only for legacy exports. NPZ preparation uses one origin."""
    result = {name: ats.info.get(name) for name in ("dft_band_gap", "energy_above_hull")}
    result.update(spacegroup=sym, variants=[])
    for perm in perms:
        for variant in (ats, permute_axes(ats, [1, 0, 2]), permute_axes(ats, [2, 1, 0])):
            result["variants"].append(one_json(variant, perm, direct, wrap))
    return result
