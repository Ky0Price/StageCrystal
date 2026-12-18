"""Periodic label smoothing for training and token-weighted hard CE for validation."""
import numpy as np
import torch

from ..data.dataset import apply_random_shift, bucket_batches
from ..models.factory import build_coord
from .losses import coordinate_loss
from .optim import train


def _batch(data, x, ids):
    width = int(data.lengths[ids].max())
    cond = None if data.cond is None else data.cond[ids]
    return data.z[ids, :width], x[ids, :width], data.p[ids], data.n[ids], cond


def epoch_batches(data, cfg, epoch):
    opts = cfg["training"]
    x, _ = apply_random_shift(data.x, opts["shift_scale"], opts["anchor_prob"],
                              cfg["seed"], epoch, opts["anchor_stream"])
    for ids in bucket_batches(data.lengths, cfg["data"]["bucket_edges"],
                              opts["batch_size"], cfg["seed"], epoch):
        yield _batch(data, x, ids)


def batch_loss(model, batch, opts):
    z, x, p, n, cond = batch
    ce, valid = coordinate_loss(model, z, x, p, n, opts["smoothing_neighbor"], cond=cond)
    count = valid.sum()
    return ce.sum() / count, count


def validate(model, data, opts):
    ids = np.argsort(data.lengths, kind="stable")
    size = opts["val_batch_size"]
    total = torch.zeros(2, device=data.z.device, dtype=torch.float64)
    for i in range(0, len(data), size):
        z, x, p, n, cond = _batch(data, data.x, ids[i:i+size])
        ce, mask = coordinate_loss(model, z, x, p, n, smoothing_neighbor=0.0, cond=cond)
        total[0] += ce.double().sum()
        total[1] += mask.sum()
    if int(total[1]) != 3 * data.lengths.sum():
        raise RuntimeError("Incomplete validation coverage")
    return dict(val_ce=float(total[0] / total[1]), val_tokens=int(total[1]))


def train_coord(cfg):
    return train(cfg, build_coord, epoch_batches, batch_loss, validate, "val_ce")
