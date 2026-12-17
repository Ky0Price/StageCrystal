from unittest import TestCase

import numpy as np
import torch

from stagecrystal.data.dataset import apply_random_shift, bucket_batches
from stagecrystal.training.losses import circular_ce, lattice_l1
from stagecrystal.training.optim import learning_rate


class TrainingTests(TestCase):
    def test_periodic_wrap(self):
        logits = torch.randn(2, 100, requires_grad=True)
        targets = torch.tensor([0, 99])
        ce = circular_ce(logits, targets, 0.02)
        weights = torch.zeros_like(logits)
        weights[0, [99, 0, 1]] = torch.tensor([0.02, 0.96, 0.02])
        weights[1, [98, 99, 0]] = torch.tensor([0.02, 0.96, 0.02])
        torch.testing.assert_close(ce, -(weights * logits.log_softmax(-1)).sum(1))
        ce.sum().backward()
        torch.testing.assert_close(logits.grad, logits.softmax(-1) - weights)

    def test_anchor_rng(self):
        x = torch.zeros(10000, 2, 3)
        before = torch.random.get_rng_state()
        y, shifts = apply_random_shift(x, 0.3, 0.5, 2025, 1, 50)
        anchored = shifts.eq(0).all(dim=-1)
        self.assertAlmostEqual(float(anchored.float().mean()), 0.5, delta=0.02)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        self.assertTrue(torch.equal(y[:, 0], y[:, 1]))
        self.assertTrue(((y >= 0) & (y < 1)).all())
        _, full = apply_random_shift(x, 0.3, 0, 2025, 1, 50)
        torch.testing.assert_close(full[~anchored], shifts[~anchored])

    def test_buckets(self):
        n = np.arange(107) % 20 + 1
        for epoch in (1, 2):
            batches = bucket_batches(n, [5, 10, 15, 20], 8, 2025, epoch)
            self.assertEqual(len(batches), 14)
            np.testing.assert_array_equal(np.sort(np.concatenate(batches)), np.arange(len(n)))

    def test_schedule_and_scale(self):
        options = dict(lr=3e-4, min_lr=1e-6, warmup_fraction=0.05)
        self.assertEqual(learning_rate(4240, 84800, options), options["lr"])
        self.assertEqual(learning_rate(84800, 84800, options), options["min_lr"])
        p = torch.tensor([[10., 10., 10., 180., 180., 180.]])
        self.assertEqual(lattice_l1(p, torch.zeros_like(p), p[0].tolist()).item(), 1)
