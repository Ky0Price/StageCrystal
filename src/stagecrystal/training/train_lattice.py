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
    pred = torch.cat([model(data.z[i:i+size], lengths=data.n[i:i+size])
                      for i in range(0, len(data), size)]).double().cpu().numpy()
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
        yield data.z[idx], data.p[idx], data.n[idx]


def batch_loss(model, batch, opts):
    z, p, n = batch
    return lattice_l1(model(z, lengths=n), p, opts["scale"]), len(z)


def train_lattice(cfg):
    return train(cfg, build_lattice, epoch_batches, batch_loss, validate, "val_l1")
