"""Tokenwise cross entropy and normalized cell error."""
import torch
from torch.nn import functional as F


def circular_ce(logits, target, smoothing_neighbor):
    s = smoothing_neighbor
    if not 0 <= s <= 0.5:
        raise ValueError("smoothing_neighbor must be in [0, 0.5]")
    lp = F.log_softmax(logits.float(), dim=-1)

    def nll(index):
        return -lp.gather(-1, index.unsqueeze(-1)).squeeze(-1)

    bins = logits.size(-1)
    return (1 - 2*s) * nll(target) + s * (nll((target - 1) % bins) + nll((target + 1) % bins))


def coordinate_loss(model, z, x, lattice, lengths, smoothing_neighbor, cond=None):
    target = (x.flatten(1) * model.num_bins).long().clamp(0, model.num_bins - 1)
    prev = F.pad(target[:, :-1], (1, 0))
    logits = model.forward_sdpa(z, lattice, prev, cond=cond, lengths=lengths)
    if model.training and smoothing_neighbor:
        ce = circular_ce(logits, target, smoothing_neighbor)
    else:
        ce = F.cross_entropy(logits.transpose(1, 2).float(), target, reduction="none")
    valid = torch.arange(target.size(1), device=z.device) < lengths[:, None] * 3
    return ce.masked_fill(~valid, 0), valid


def lattice_l1(pred, target, scale):
    return ((pred.float() - target).abs() / target.new_tensor(scale)).mean()
