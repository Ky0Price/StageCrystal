"""In-memory single-origin dataset and independent augmentation streams."""
from pathlib import Path

import numpy as np
import torch


class Cache:
    def __init__(self, path, max_atoms, device):
        with np.load(Path(path)) as data:
            n = np.diff(data["ptr"])
            if (not len(n) or n.min() < 1 or n.max() > max_atoms or data["ptr"][0] != 0
                    or not np.array_equal(data["group"], np.arange(len(n) + 1))):
                raise ValueError("Expected one nonempty sequence per crystal within data.max_atoms")
            mask = np.arange(n.max()) < n[:, None]
            z = np.zeros(mask.shape, dtype=np.int64)
            x = np.zeros((*mask.shape, 3), dtype=np.float32)
            z[mask], x[mask] = data["Z"], data["coords"]
            p = data["prop"].astype(np.float32)
            if np.any(x[:, 0] != 0) or p.shape != (len(n), 6):
                raise ValueError("Expected anchored coordinates and six cell parameters")
            cond = data["cond"].astype(np.float32) if "cond" in data.files else None
            if cond is not None:
                if cond.ndim == 1:
                    cond = cond[:, None]
                if len(cond) != len(n):
                    raise ValueError("Condition array length mismatch")
        self.lengths = n
        self.z, self.x, self.p, self.n = (torch.as_tensor(a, device=device) for a in (z, x, p, n))
        self.cond = None if cond is None else torch.as_tensor(cond, device=device)

    def __len__(self):
        return len(self.lengths)


def bucket_batches(lengths, edges, batch_size, seed, epoch):
    n = np.asarray(lengths)
    if n.min() < 1 or n.max() > edges[-1] or np.any(np.diff(edges) <= 0):
        raise ValueError("bucket_edges must increase and cover every length")
    rng = np.random.default_rng([seed, epoch])
    batches, carry = [], []
    for lo, hi in zip([0] + edges[:-1], edges):
        ids = np.flatnonzero((n > lo) & (n <= hi))
        rng.shuffle(ids)
        stop = len(ids) // batch_size * batch_size
        batches.extend(ids[:stop].reshape(-1, batch_size))
        carry.extend(ids[stop:])
    batches.extend(np.asarray(carry[i:i+batch_size]) for i in range(0, len(carry), batch_size))
    rng.shuffle(batches)
    return batches


def apply_random_shift(coords, shift_scale, anchor_prob, seed, epoch, anchor_stream):
    """Keep anchor_prob of origins fixed. Neither RNG advances model dropout."""
    if not 0 <= anchor_prob <= 1 or shift_scale < 0:
        raise ValueError("Invalid augmentation settings")
    rng = torch.Generator(device=coords.device).manual_seed(seed + epoch)
    shape = (len(coords), 1, coords.size(-1))
    shifts = (torch.rand(shape, device=coords.device, generator=rng) - 0.5) * shift_scale
    draws = np.random.default_rng([seed, epoch, anchor_stream]).random(len(coords))
    shifts[torch.as_tensor(draws >= 1 - anchor_prob, device=coords.device)] = 0
    shifted = torch.where(shifts.ne(0).any(-1, keepdim=True), (coords + shifts) % 1, coords)
    return shifted, shifts
