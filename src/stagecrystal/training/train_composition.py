"""Property-conditioned autoregressive chemical composition training."""
import numpy as np
import torch

from ..models.composition import build_composition_sequence
from ..models.factory import build_composition
from .optim import train


def epoch_batches(data, cfg, epoch):
    ids = np.random.default_rng([cfg["seed"], epoch]).permutation(len(data))
    size = cfg["training"]["batch_size"]
    for i in range(0, len(ids), size):
        idx = ids[i:i + size]
        width = int(data.lengths[idx].max())
        cond = None if data.cond is None else data.cond[idx]
        yield data.z[idx, :width], data.n[idx], cond


def batch_loss(model, batch, opts):
    z, lengths, cond = batch
    seq = build_composition_sequence(z, lengths, model.BOS, model.EOS, model.PAD)
    _, loss = model(seq, cond=cond, return_loss=True)
    # Each sequence predicts length element tokens plus EOS.
    return loss, (lengths + 1).sum()


def validate(model, data, opts):
    size = opts["val_batch_size"]
    total = torch.zeros(2, device=data.z.device, dtype=torch.float64)
    for i in range(0, len(data), size):
        sl = slice(i, i + size)
        width = int(data.lengths[sl].max())
        z = data.z[sl, :width]
        lengths = data.n[sl]
        cond = None if data.cond is None else data.cond[sl]
        seq = build_composition_sequence(z, lengths, model.BOS, model.EOS, model.PAD)
        _, loss = model(seq, cond=cond, return_loss=True)
        weight = (lengths + 1).sum()
        total[0] += loss.double() * weight
        total[1] += weight
    return dict(val_ce=float(total[0] / total[1]), val_tokens=int(total[1]))


def train_composition(cfg):
    return train(cfg, build_composition, epoch_batches, batch_loss, validate, "val_ce")
