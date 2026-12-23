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
from stagecrystal.inference.inverse import generate_inverse
from stagecrystal.training.train_composition import train_composition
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
            # Size-adaptive multi-scale sigma schedule check
            g["protocols"]["size_multiscale"] = {
                "K": 2,
                "size_schedules": [
                    {"max_atoms": 1, "schedule": [{"count": 1, "temperature": 0.8, "top_k": 5, "sigma": 0.05},
                                                  {"count": 1, "temperature": 1.5, "top_k": 10, "sigma": 0.80}]},
                    {"max_atoms": 2, "schedule": [{"count": 1, "temperature": 0.8, "top_k": 5, "sigma": 0.05},
                                                  {"count": 1, "temperature": 1.5, "top_k": 10, "sigma": 0.35}]},
                ],
            }
            g["protocol"] = "size_multiscale"
            ms_out = generate(cfg)
            with np.load(ms_out / "candidates.npz") as data:
                self.assertEqual(data["coords"].shape, (2, 2, 2, 3))
                self.assertTrue(np.isfinite(data["prop"]).all())
            g["protocol"] = "multi"
            cfg["sweep"] = dict(grid=[[1.5, 10, 0.55]], modes=["pinned"])
            sweep(cfg)
            g["use_lock"] = True
            locked = generate(cfg)
            with np.load(locked / "candidates.npz") as data:
                self.assertTrue((data["coords"][:, :, 0] == 0).all())
            (root / "outputs/selection.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                generate(cfg)

    def test_bandgap_inverse_cpu_pipeline(self):
        old = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old)
        torch.set_num_threads(1)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            crystals = [
                (Structure(Lattice.cubic(4.0), ["Li"], [[0, 0, 0]]), "3.1"),
                (Structure(Lattice.cubic(5.0), ["Na", "Cl"], [[0, 0, 0], [0.5] * 3]), "2.9"),
                (Structure(Lattice.cubic(4.5), ["Mg", "O"], [[0, 0, 0], [0.5] * 3]), ""),
            ]
            for split in ("train", "val"):
                with (root / f"{split}.csv").open("w", encoding="utf-8", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(["material_id", "cif", "dft_band_gap"])
                    for i, (structure, gap) in enumerate(crystals):
                        writer.writerow([i, structure.to(fmt="cif"), gap])

            cfg = load_config(CONFIG / "bandgap/generate_3ev.yaml")
            cfg["runtime"].update(device="cpu", num_workers=1)
            cfg["data"].update(dir=tmp, raw_dir=tmp, max_atoms=2, bucket_edges=[1, 2], diag_size=2)
            cfg["composition"].update(max_atoms=4, d_model=16, nhead=2, num_layers=1, dim_feedforward=32)
            cfg["lattice"].update(max_atoms=4, d_cond=4, d_model=16, num_heads=2, num_layers=1,
                                  dim_feedforward=32, film_hidden=8)
            cfg["coord"].update(max_length=16, d_model=16, n_head=4, d_head=8, d_ff=32, n_layer=1)
            prep(cfg)
            with np.load(root / "train.npz") as data:
                self.assertEqual(data["cond"].shape, (2, 1))

            for name, preset, runner in (
                ("comp", "bandgap/composition.yaml", train_composition),
                ("lat", "bandgap/lattice.yaml", train_lattice),
                ("coord", "bandgap/coord.yaml", train_coord),
            ):
                out = root / name
                cfg["training"] = load_config(CONFIG / preset)["training"]
                cfg["training"].update(epochs=1, batch_size=2, val_batch_size=2, save_epochs=[1],
                                       output_dir=out.as_posix())
                runner(cfg)
                self.assertTrue((out / "last.pt").exists())

            cfg["inverse"].update(
                output_dir=(root / "inv_full").as_posix(),
                composition_checkpoint=(root / "comp/last.pt").as_posix(),
                lattice_checkpoint=(root / "lat/last.pt").as_posix(),
                coord_checkpoint=(root / "coord/last.pt").as_posix(),
                num_samples=4, batch_size=2, max_atoms=2, seed=42,
            )
            res = generate_inverse(cfg)
            self.assertEqual(res["requested"], 4)
            self.assertTrue((root / "inv_full/generated.traj").exists())
            with np.load(root / "inv_full/candidates.npz") as data:
                self.assertEqual(data["coords"].shape, (4, 2, 3))
                self.assertTrue(np.allclose(data["cond"], 3.0))

            # Prefix ablation end-to-end check
            cfg["coord"].update(condition_mode="prefix", max_length=32)
            pref_out = root / "coord_prefix"
            cfg["training"] = load_config(CONFIG / "bandgap/coord_prefix.yaml")["training"]
            cfg["training"].update(epochs=1, batch_size=2, val_batch_size=2, save_epochs=[1],
                                   output_dir=pref_out.as_posix())
            train_coord(cfg)
            cfg["inverse"].update(
                output_dir=(root / "inv_prefix").as_posix(),
                coord_checkpoint=(pref_out / "last.pt").as_posix(),
            )
            res_pref = generate_inverse(cfg)
            self.assertEqual(res_pref["requested"], 4)
            self.assertTrue((root / "inv_prefix/candidates.npz").exists())
