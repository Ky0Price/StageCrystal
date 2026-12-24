"""Lattice regression with full validation in physical units."""
import numpy as np
import torch

from ..models.factory import build_lattice
from .losses import lattice_l1
from .optim import train


def volume(p):
    a, b, c = np.cos(np.deg2rad(p[:, 3:])).T
    return p[:, :3].prod(1) * np.sqrt(np.maximum(0, 1 + 2*a*b*c - a*a - b*b - c*c))


def validate(model, data, opts):
    size = opts["val_batch_size"]
    preds = []
    for i in range(0, len(data), size):
        cond = None if data.cond is None else data.cond[i:i+size]
        preds.append(model(data.z[i:i+size], cond=cond, lengths=data.n[i:i+size]))
    pred = torch.cat(preds).double().cpu().numpy()
    target = data.p.double().cpu().numpy()
    delta = abs(pred - target)
    ratio = volume(pred) / volume(target)
    return dict(val_l1=float((delta / opts["scale"]).mean()),
                mae_lengths=delta[:, :3].mean(0).tolist(), mae_angles=delta[:, 3:].mean(0).tolist(),
                mape_lengths=(delta[:, :3] / target[:, :3]).mean(0).tolist(),
                mape_angles=(delta[:, 3:] / target[:, 3:]).mean(0).tolist(),
                volume_p10_med_p90=np.percentile(ratio, [10, 50, 90]).tolist(),
                nonpositive=int((ratio <= 0).sum()))


def epoch_batches(data, cfg, epoch):
    ids = np.random.default_rng([cfg["seed"], epoch]).permutation(len(data))
    size = cfg["training"]["batch_size"]
    for i in range(0, len(ids), size):
        idx = ids[i:i+size]
        cond = None if data.cond is None else data.cond[idx]
        yield data.z[idx], data.p[idx], data.n[idx], cond


def batch_loss(model, batch, opts):
    z, p, n, cond = batch
    temp = float(opts.get("train_temperature", 0.0))
    return lattice_l1(model(z, cond=cond, lengths=n, temperature=temp), p, opts["scale"]), len(z)


def train_lattice(cfg):
    if cfg["lattice"].get("type", "regression") == "flow":
        from .train_lattice_flow import train_lattice_flow
        return train_lattice_flow(cfg)
    return train(cfg, build_lattice, epoch_batches, batch_loss, validate, "val_l1")
