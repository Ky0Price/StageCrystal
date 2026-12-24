"""Composition-only generation (L1-FiLM, SPD(3) flow, and hybrid), validation grid, and selection lock."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ..config import save_config
from ..evaluation.matcher import evaluate, output_dir
from ..models.factory import build_coord, build_lattice, load_checkpoint_weights, load_flow_stats
from ..runtime import setup
from .decoder import Decoder


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fingerprint(cfg):
    g = cfg["generation"]
    data = Path(cfg["data"]["dir"])
    return dict(
        lattice=_sha(g["lattice_checkpoint"]),
        coord=_sha(g["coord_checkpoint"]),
        val=_sha(data / "val.npz"),
        diag=_sha(data / "diag.npy"),
        models=[cfg["lattice"], cfg["coord"]],
        evaluation=cfg["evaluation"],
        width=cfg["data"]["max_atoms"],
        batch_size=g["batch_size"],
        seeds=g["seeds"],
        precision=cfg["runtime"]["precision"],
        attempt_stride=g["attempt_stride"],
    )


def apply_lock(cfg):
    g = cfg["generation"]
    path = Path(g["output_dir"]) / "selection.json"
    if _sha(path) != path.with_suffix(".sha256").read_text().strip():
        raise ValueError("Selection SHA256 mismatch")
    lock = json.loads(path.read_text(encoding="utf-8"))
    if lock["fingerprint"] != _fingerprint(cfg):
        raise ValueError("Selection inputs or protocol changed")
    g["mode"] = lock["best"]["mode"]
    g["protocols"]["multi"] = lock["best"]["settings"]


def compositions(cfg, device):
    directory = Path(cfg["data"]["dir"])
    split = cfg["generation"]["split"]
    if split not in ("val", "test"):
        raise ValueError("Expected val or test")
    test = split == "test"
    with np.load(directory / ("test_input.npz" if test else "val.npz")) as data:
        if test and set(data.files) != {"Z", "ptr"}:
            raise ValueError("Test input must contain only Z and ptr")
        ptr, numbers = data["ptr"], data["Z"]
    ids = np.arange(len(ptr) - 1) if test else np.load(directory / "diag.npy")
    n = np.diff(ptr)[ids]
    width = cfg["data"]["max_atoms"]
    if not len(n) or n.max() > width or n.min() < 1:
        raise ValueError("Invalid composition lengths")
    z = np.zeros((len(ids), width), dtype=np.int64)
    for row, i in enumerate(ids):
        seq = numbers[ptr[i] : ptr[i + 1]]
        if np.any(seq[1:] < seq[:-1]) or seq.min() <= 0:
            raise ValueError("Expected sorted positive atomic numbers")
        z[row, : len(seq)] = seq
    return ids, torch.as_tensor(z, device=device), n


def _expand_schedule(entries, expected_k):
    steps = []
    for entry in entries:
        count = int(entry["count"])
        temperature = float(entry["temperature"])
        top_k = int(entry["top_k"])
        scale = float(entry.get("tau", entry.get("sigma", 0.0)))
        if count < 1 or top_k < 1 or scale < 0 or temperature < 0:
            raise ValueError(f"Invalid schedule entry: {entry}")
        steps.extend([(temperature, top_k, scale)] * count)
    if len(steps) != expected_k:
        raise ValueError(f"Schedule expands to {len(steps)} attempts, expected K={expected_k}")
    return steps


def _resolve_groups(params, lengths, order):
    attempts = int(params["K"])
    if attempts < 1:
        raise ValueError("Invalid candidate count")
    if "size_schedules" in params:
        buckets = params["size_schedules"]
        if not buckets:
            raise ValueError("Empty size_schedules")
        expanded = []
        prev_cap = 0
        for bucket in buckets:
            cap = bucket.get("max_atoms")
            if cap is not None:
                cap = int(cap)
                if cap <= prev_cap:
                    raise ValueError("size_schedules max_atoms must be strictly increasing")
                prev_cap = cap
            expanded.append((cap, _expand_schedule(bucket["schedule"], attempts)))
        assigned = [[] for _ in expanded]
        for idx in order:
            n_atoms = int(lengths[idx])
            placed = False
            for b_idx, (cap, _) in enumerate(expanded):
                if cap is None or n_atoms <= cap:
                    assigned[b_idx].append(int(idx))
                    placed = True
                    break
            if not placed:
                raise ValueError(f"Composition length {n_atoms} exceeds all size_schedules max_atoms")
        return [
            (np.array(indices, dtype=np.int64), steps)
            for indices, (_, steps) in zip(assigned, expanded)
            if indices
        ]
    if "schedule" in params:
        return [(order, _expand_schedule(params["schedule"], attempts))]
    scale = float(params.get("tau", params.get("sigma", 0.0)))
    temperature = float(params["temperature"])
    top_k = int(params["top_k"])
    if scale < 0 or temperature < 0 or top_k < 1:
        raise ValueError("Negative noise or temperature")
    return [(order, [(temperature, top_k, scale)] * attempts)]


def make_hybrid_portfolio(p_flow: np.ndarray, p_l1: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """Combine flow-matching and L1-FiLM lattices into a balanced K-candidate portfolio.

    For K=20 (matching the paper's StageCrystal-Hybrid configuration):
      - Slot 0: flow mode (first flow candidate)
      - Slot 1: L1-FiLM low-perturbation candidate (first L1 candidate)
      - Slots 2..10: 9 evenly spaced flow exploration candidates
      - Slots 11..19: 9 evenly spaced L1-FiLM exploration candidates
    """
    num_targets, attempts, _ = p_flow.shape
    if p_l1.shape != p_flow.shape:
        raise ValueError(f"Hybrid lattice shapes do not match: {p_flow.shape} vs {p_l1.shape}")
    if attempts < 2:
        raise ValueError("Hybrid portfolio requires K >= 2")
    out = np.empty_like(p_flow)
    n_flow_extra = (attempts - 2) // 2
    n_l1_extra = attempts - 2 - n_flow_extra

    out[:, 0] = p_flow[:, 0]
    out[:, 1] = p_l1[:, 0]

    if n_flow_extra > 0:
        f_idx = np.round(np.linspace(min(2, attempts - 1), attempts - 1, n_flow_extra)).astype(int)
        out[:, 2 : 2 + n_flow_extra] = p_flow[:, f_idx]
    if n_l1_extra > 0:
        o_sm = np.round(np.linspace(1, attempts - 1, n_l1_extra)).astype(int)
        o_bg = np.round(np.linspace(min(2, attempts - 1), attempts - 1, n_l1_extra)).astype(int)
        large = lengths >= 11
        if (~large).any():
            out[~large, 2 + n_flow_extra :] = p_l1[~large][:, o_sm]
        if large.any():
            out[large, 2 + n_flow_extra :] = p_l1[large][:, o_bg]
    return out


class Generator:
    def __init__(self, cfg, device, dtype):
        g = cfg["generation"]
        self.device, self.dtype = device, dtype
        self.ids, self.z, self.n = compositions(cfg, device)
        self.order = np.argsort(self.n, kind="stable")
        self.lengths = torch.as_tensor(self.n, device=device)
        self.lattice_type = cfg["lattice"].get("type", "regression")
        self.lat, self.coord = build_lattice(cfg), build_coord(cfg)
        for model, path in ((self.lat, g["lattice_checkpoint"]), (self.coord, g["coord_checkpoint"])):
            load_checkpoint_weights(model, path)
            model.eval().requires_grad_(False).to(device)
        self.v_mean = self.v_std = None
        if self.lattice_type == "flow":
            self.v_mean, self.v_std = load_flow_stats(g["lattice_checkpoint"])
            self.v_mean = self.v_mean.to(device)
            self.v_std = self.v_std.to(device)

        self.hybrid_l1_lat = None
        if g.get("hybrid_l1_checkpoint"):
            if "hybrid_l1_lattice" not in cfg:
                raise KeyError("Hybrid mode requires 'hybrid_l1_lattice' config section")
            self.hybrid_l1_lat = build_lattice({"lattice": cfg["hybrid_l1_lattice"]})
            load_checkpoint_weights(self.hybrid_l1_lat, g["hybrid_l1_checkpoint"])
            self.hybrid_l1_lat.eval().requires_grad_(False).to(device)

        self.decoder = None

    @torch.no_grad()
    def _sample_l1_lattices(self, model, params, base_seed, batch_size):
        attempts = int(params["K"])
        groups = _resolve_groups(params, self.n, self.order)
        cells = np.empty((len(self.z), attempts, 6), dtype=np.float32)
        for g_idx, (group_order, schedule) in enumerate(groups):
            group_offset = 100000 * g_idx if len(groups) > 1 else 0
            for a, (_, _, sigma) in enumerate(schedule):
                for b, i in enumerate(range(0, len(group_order), batch_size)):
                    ids = group_order[i : i + batch_size]
                    idx = np.resize(ids, batch_size)
                    seed = base_seed + group_offset + 1000 * (a + 1) + 2 * b
                    torch.manual_seed(seed)
                    p = model(self.z[idx], lengths=self.lengths[idx], temperature=sigma)
                    cells[ids, a] = p[: len(ids)].cpu().numpy()
        return cells

    @torch.no_grad()
    def _sample_flow_lattices(self, params, groups, base_seed, batch_size):
        attempts = int(params["K"])
        tau_mat = np.zeros((len(self.z), attempts), dtype=np.float32)
        for group_order, schedule in groups:
            tau_vec = np.array([entry[2] for entry in schedule], dtype=np.float32)
            tau_mat[group_order] = tau_vec[None, :]
        n_steps = int(params.get("ode_steps", 32))
        cfg_w = float(params.get("cfg_w", 1.0))
        use_sobol = bool(params.get("use_sobol", False))
        return self.lat.sample_lattices(
            self.z,
            self.lengths,
            self.v_mean,
            self.v_std,
            taus=tau_mat,
            cfgs=[cfg_w] * attempts,
            n_steps=n_steps,
            use_sobol=use_sobol,
            seed=base_seed,
            batch_size=batch_size,
        )

    @torch.no_grad()
    def run(self, cfg, directory):
        g = cfg["generation"]
        params = g["protocols"][g["protocol"]]
        size, attempts = g["batch_size"], int(params["K"])
        if attempts < 1 or g["mode"] not in ("free", "pinned"):
            raise ValueError("Invalid candidate count or origin mode")
        groups = _resolve_groups(params, self.n, self.order)
        save_config(cfg, directory)
        cells = np.empty((attempts, len(self.z), 6), dtype=np.float32)
        coords = np.empty((attempts, *self.z.shape, 3), dtype=np.float32)
        base_seed = g["seeds"][g["split"]]

        precomputed = None
        if self.lattice_type == "flow":
            p_flow = self._sample_flow_lattices(params, groups, base_seed, size)
            if self.hybrid_l1_lat is not None and params.get("hybrid", False):
                l1_protocol = params.get("hybrid_l1_protocol", "size_multiscale")
                l1_params = g["protocols"][l1_protocol]
                p_l1 = self._sample_l1_lattices(self.hybrid_l1_lat, l1_params, base_seed, size)
                precomputed = make_hybrid_portfolio(p_flow, p_l1, self.n)
            else:
                precomputed = p_flow

        for g_idx, (group_order, schedule) in enumerate(groups):
            group_offset = 100000 * g_idx if len(groups) > 1 else 0
            for a, (temperature, top_k, sigma) in enumerate(schedule):
                for b, i in enumerate(range(0, len(group_order), size)):
                    ids = group_order[i : i + size]
                    idx = np.resize(ids, size)
                    seed = base_seed + group_offset + g["attempt_stride"] * (a + 1) + 2 * b
                    torch.manual_seed(seed)
                    z = self.z[idx]
                    if precomputed is not None:
                        p = torch.as_tensor(precomputed[idx, a], device=self.device, dtype=torch.float32)
                    else:
                        p = self.lat(z, lengths=self.lengths[idx], temperature=sigma)
                    with torch.autocast(
                        self.device.type,
                        dtype=self.dtype,
                        enabled=self.dtype != torch.float32,
                        cache_enabled=False,
                    ):
                        if self.decoder is None:
                            self.decoder = Decoder(self.coord, z, p, g["use_cuda_graph"], g["graph_warmup"])
                        x = self.decoder.sample(
                            z,
                            p,
                            3 * int(self.n[idx].max()),
                            temperature,
                            top_k,
                            seed + 1,
                            pinned=g["mode"] == "pinned",
                        )
                    coords[a, ids] = x[: len(ids)].cpu().numpy()
                    cells[a, ids] = p[: len(ids)].cpu().numpy()
        np.savez(
            directory / "candidates.npz",
            ids=self.ids,
            Z=self.z.cpu().numpy(),
            prop=cells,
            coords=coords,
        )
        return directory


def generate(cfg):
    device, dtype = setup(cfg)
    if cfg["generation"]["use_lock"]:
        apply_lock(cfg)
    return Generator(cfg, device, dtype).run(cfg, output_dir(cfg))


def sweep(cfg):
    cfg = deepcopy(cfg)
    device, dtype = setup(cfg)
    g = cfg["generation"]
    g.update(split="val", protocol="multi", use_lock=False)
    fingerprint = _fingerprint(cfg)
    run = Generator(cfg, device, dtype)
    rows = []
    root = Path(g["output_dir"])
    for mode in cfg["sweep"]["modes"]:
        g["mode"] = mode
        for i, (temperature, k, sigma) in enumerate(cfg["sweep"]["grid"]):
            settings = dict(K=g["protocols"]["multi"]["K"], temperature=temperature, top_k=k, sigma=sigma)
            g["protocols"]["multi"] = settings
            out = root / "sweep" / mode / str(i)
            run.run(cfg, out)
            rows.append(dict(mode=mode, settings=settings, metrics=evaluate(cfg, out)))

    def rank(row):
        metrics, params = row["metrics"], row["settings"]
        return (
            metrics["geom_strict"]["matches"],
            metrics.get("legacy", {}).get("matches", 0),
            -params["sigma"],
            -params["temperature"],
        )

    if _fingerprint(cfg) != fingerprint:
        raise ValueError("Inputs changed during sweep")
    result = dict(fingerprint=fingerprint, best=max(rows, key=rank), grid=rows)
    path = root / "selection.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    path.with_suffix(".sha256").write_text(_sha(path) + "\n", encoding="utf-8")
    return result
