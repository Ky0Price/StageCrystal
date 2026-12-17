import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
from pymatgen.core import Lattice, Structure
import torch

from stagecrystal.config import load_config
from stagecrystal.data.prep import prep
from stagecrystal.evaluation.matcher import evaluate
from stagecrystal.inference.generate import generate, sweep
from stagecrystal.training.train_coord import train_coord
from stagecrystal.training.train_lattice import train_lattice


CONFIG = Path(__file__).resolve().parents[1] / "configs"


class SmokeTest(TestCase):
    def test_cpu_pipeline(self):
        old = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old)
        torch.set_num_threads(1)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            crystals = [Structure(Lattice.cubic(4), ["Li"], [[0, 0, 0]]),
                        Structure(Lattice.cubic(5), ["Na", "Cl"], [[0, 0, 0], [0.5]*3])]
            for split in ("train", "val", "test"):
                with (root / f"{split}.csv").open("w", encoding="utf-8", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(["material_id", "cif"])
                    for i, structure in enumerate(crystals):
                        writer.writerow([i, structure.to(fmt="cif")])
            cfg = load_config(CONFIG / "mp20_65m_eval.yaml")
            cfg["runtime"].update(device="cpu", num_workers=1)
            cfg["data"].update(dir=tmp, raw_dir=tmp, max_atoms=2, bucket_edges=[1, 2], diag_size=2)
            cfg["lattice"].update(max_atoms=2, d_cond=2, d_model=16, num_heads=2, num_layers=1,
                                  dim_feedforward=32, film_hidden=8)
            cfg["coord"].update(max_length=7, d_model=16, n_head=2, d_head=8, d_ff=32, n_layer=1)
            prep(cfg)
            with np.load(root / "test_input.npz") as data:
                self.assertEqual(set(data.files), {"ptr", "Z"})
            for stage, runner in (("lat", train_lattice), ("coord", train_coord)):
                out = root / stage
                preset = "lattice" if stage == "lat" else stage
                cfg["training"] = load_config(CONFIG / f"mp20_65m_{preset}.yaml")["training"]
                cfg["training"].update(epochs=1, batch_size=2, val_batch_size=1, save_epochs=[1],
                                       output_dir=out.as_posix())
                runner(cfg)
                self.assertTrue((out / "resolved_config.yaml").exists())
                self.assertTrue((out / "ep1.pt").exists())
                record = json.loads((out / "metrics.jsonl").read_text())
                self.assertEqual(record["step"], 1)
            self.assertEqual(record["val_tokens"], 9)
            g = cfg["generation"]
            g.update(batch_size=2, output_dir=(root / "outputs").as_posix(),
                     lattice_checkpoint=(root / "lat/best_val_l1.pt").as_posix(),
                     coord_checkpoint=(root / "coord/best_val_ce.pt").as_posix())
            g["protocols"]["multi"]["K"] = 2
            generated = generate(cfg)
            with np.load(generated / "candidates.npz") as data:
                self.assertEqual(data["coords"].shape, (2, 2, 2, 3))
                self.assertTrue(np.isfinite(data["prop"]).all())
            self.assertEqual(evaluate(cfg)["candidate_count"], 4)
            cfg["sweep"] = dict(grid=[[1.5, 10, 0.55]], modes=["pinned"])
            sweep(cfg)
            g["use_lock"] = True
            locked = generate(cfg)
            with np.load(locked / "candidates.npz") as data:
                self.assertTrue((data["coords"][:, :, 0] == 0).all())
            (root / "outputs/selection.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                generate(cfg)
