from pathlib import Path
from unittest import TestCase

from ase import Atoms

from stagecrystal.config import load_config
from stagecrystal.evaluation.matcher import clearance, compare_one


class MatcherTests(TestCase):
    def setUp(self):
        self.opts = load_config(Path(__file__).resolve().parents[1] / "configs/base.yaml")["evaluation"]

    def test_self_images(self):
        atoms = Atoms("Li", cell=[[3, 0, 0], [6, 0.4, 0], [0, 0, 4]], pbc=True)
        self.assertAlmostEqual(clearance(atoms), 0.4)
        self.assertIsNone(compare_one(atoms, atoms, self.opts)[1]["geom_strict"])

    def test_pair_across_boundary(self):
        atoms = Atoms("Li2", scaled_positions=[[0, 0, 0], [0.95, 0, 0]], cell=[4]*3, pbc=True)
        self.assertAlmostEqual(clearance(atoms), 0.2)
        self.assertAlmostEqual(clearance(atoms, cutoff=0.5), 0.2)

    def test_cutoff_handles_flat_cell(self):
        atoms = Atoms("Li2", positions=[[0, 0, 0], [0, 0, 0.025]],
                      cell=[[10, 0, 0], [0, 10, 0], [3.7, 2.9, 0.05]], pbc=True)
        self.assertAlmostEqual(clearance(atoms, cutoff=0.5), 0.025, places=6)

    def test_volume(self):
        atoms = Atoms("Li", cell=[0.4]*3, pbc=True)
        self.assertIsNone(compare_one(atoms, atoms, self.opts)[0])
        self.opts["min_vol"] = atoms.cell.volume
        self.assertIsNone(compare_one(atoms, atoms, self.opts)[0])

    def test_identical_and_strict(self):
        atoms = Atoms("LiF", scaled_positions=[[0, 0, 0], [0.5]*3], cell=[4]*3, pbc=True)
        scores = compare_one(atoms, atoms.copy(), self.opts)[1]
        self.assertAlmostEqual(scores["geom_strict"], 0)
        self.assertNotIn("legacy", scores)
        self.opts["include_legacy"] = True
        self.assertAlmostEqual(compare_one(atoms, atoms, self.opts)[1]["legacy"], 0)
        self.opts["allow_subset"] = True
        with self.assertRaises(ValueError):
            compare_one(atoms, atoms, self.opts)
