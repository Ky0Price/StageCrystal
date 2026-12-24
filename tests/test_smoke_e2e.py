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
from stagecrystal.training.swa import average_checkpoints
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

    def test_flow_swa_hybrid_cpu_pipeline(self):
        old = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old)
        torch.set_num_threads(1)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            crystals = [
                Structure(Lattice.cubic(4.0), ["Li"], [[0, 0, 0]]),
                Structure(Lattice.cubic(5.0), ["Na", "Cl"], [[0, 0, 0], [0.5] * 3]),
            ]
            for split in ("train", "val", "test"):
                with (root / f"{split}.csv").open("w", encoding="utf-8", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(["material_id", "cif"])
                    for i, structure in enumerate(crystals):
                        writer.writerow([i, structure.to(fmt="cif")])

            base_cfg = load_config(CONFIG / "mp20_65m_eval.yaml")
            base_cfg["runtime"].update(device="cpu", num_workers=1)
            base_cfg["data"].update(dir=tmp, raw_dir=tmp, max_atoms=2, bucket_edges=[1, 2], diag_size=2)
            base_cfg["lattice"].update(max_atoms=2, d_cond=2, d_model=16, num_heads=2, num_layers=1,
                                       dim_feedforward=32, film_hidden=8)
            base_cfg["coord"].update(max_length=7, d_model=16, n_head=2, d_head=8, d_ff=32, n_layer=1)
            prep(base_cfg)

            # Train tiny L1 lattice + 2-epoch coordinate model for SWA
            base_cfg["training"] = load_config(CONFIG / "mp20_65m_lattice.yaml")["training"]
            base_cfg["training"].update(epochs=1, batch_size=2, val_batch_size=2, save_epochs=[1],
                                        output_dir=(root / "lat_l1").as_posix())
            train_lattice(base_cfg)

            base_cfg["training"] = load_config(CONFIG / "mp20_65m_coord.yaml")["training"]
            base_cfg["training"].update(epochs=2, batch_size=2, val_batch_size=2, save_epochs=[1, 2],
                                        output_dir=(root / "coord").as_posix())
            train_coord(base_cfg)
            swa_ckpt = root / "coord" / "coord_swa.pt"
            average_checkpoints([root / "coord/ep1.pt", root / "coord/ep2.pt"], swa_ckpt)

            # Train tiny SPD(3) flow-matching lattice model
            flow_cfg = load_config(CONFIG / "mp20_flow_lattice.yaml")
            flow_cfg["runtime"].update(device="cpu", num_workers=1, precision="fp32")
            flow_cfg["data"].update(dir=tmp, raw_dir=tmp, max_atoms=2, bucket_edges=[1, 2], diag_size=2)
            flow_cfg["lattice"].update(max_atoms=2, d_cond=2, d_model=16, num_heads=2, num_layers=1,
                                       dim_feedforward=32, film_hidden=8, n_flow_blocks=1, d_flow=16)
            flow_cfg["training"].update(epochs=1, batch_size=2, val_batch_size=2, n_draws=2,
                                        eval_epochs=[1], min_select_epoch=1, save_epochs=[1],
                                        val_k=2, val_ode_steps=4, output_dir=(root / "lat_flow").as_posix())
            train_lattice(flow_cfg)
            self.assertTrue((root / "lat_flow/best_flow.pt").exists())

            # Evaluate StageCrystal-Flow (greedy + size_ladder)
            eval_cfg = load_config(CONFIG / "mp20_flow_eval.yaml")
            eval_cfg["runtime"].update(device="cpu", num_workers=1, precision="fp32")
            eval_cfg["data"] = base_cfg["data"]
            eval_cfg["lattice"] = flow_cfg["lattice"]
            eval_cfg["coord"] = base_cfg["coord"]
            eval_cfg["generation"].update(
                batch_size=2,
                output_dir=(root / "out_flow").as_posix(),
                lattice_checkpoint=(root / "lat_flow/best_flow.pt").as_posix(),
                coord_checkpoint=swa_ckpt.as_posix(),
                protocol="greedy",
            )
            eval_cfg["generation"]["protocols"]["greedy"]["ode_steps"] = 4
            out_greedy = generate(eval_cfg)
            with np.load(out_greedy / "candidates.npz") as data:
                self.assertEqual(data["prop"].shape, (1, 2, 6))
                self.assertTrue(np.isfinite(data["prop"]).all())
            self.assertEqual(evaluate(eval_cfg)["candidate_count"], 2)

            eval_cfg["generation"]["protocol"] = "size_ladder"
            eval_cfg["generation"]["protocols"]["size_ladder"] = {
                "K": 2,
                "ode_steps": 4,
                "cfg_w": 1.0,
                "size_schedules": [
                    {"max_atoms": 1, "schedule": [{"count": 1, "temperature": 0.8, "top_k": 5, "tau": 0.5},
                                                  {"count": 1, "temperature": 1.5, "top_k": 10, "tau": 1.2}]},
                    {"max_atoms": 2, "schedule": [{"count": 1, "temperature": 0.8, "top_k": 5, "tau": 0.5},
                                                  {"count": 1, "temperature": 1.5, "top_k": 10, "tau": 1.0}]},
                ],
            }
            out_flow = generate(eval_cfg)
            with np.load(out_flow / "candidates.npz") as data:
                self.assertEqual(data["prop"].shape, (2, 2, 6))
                self.assertTrue(np.isfinite(data["prop"]).all())
            self.assertEqual(evaluate(eval_cfg)["candidate_count"], 4)

            # Evaluate StageCrystal-Hybrid (flow + L1-FiLM portfolio)
            hyb_cfg = load_config(CONFIG / "mp20_hybrid_eval.yaml")
            hyb_cfg["runtime"].update(device="cpu", num_workers=1, precision="fp32")
            hyb_cfg["data"] = base_cfg["data"]
            hyb_cfg["lattice"] = flow_cfg["lattice"]
            hyb_cfg["hybrid_l1_lattice"] = base_cfg["lattice"]
            hyb_cfg["coord"] = base_cfg["coord"]
            hyb_cfg["generation"].update(
                batch_size=2,
                output_dir=(root / "out_hybrid").as_posix(),
                lattice_checkpoint=(root / "lat_flow/best_flow.pt").as_posix(),
                hybrid_l1_checkpoint=(root / "lat_l1/best_val_l1.pt").as_posix(),
                coord_checkpoint=swa_ckpt.as_posix(),
                protocol="hybrid_10_10",
            )
            hyb_cfg["generation"]["protocols"]["size_multiscale"] = {
                "K": 2,
                "schedule": [
                    {"count": 1, "temperature": 0.8, "top_k": 5, "sigma": 0.05},
                    {"count": 1, "temperature": 1.5, "top_k": 10, "sigma": 0.55},
                ],
            }
            hyb_cfg["generation"]["protocols"]["hybrid_10_10"] = {
                "K": 2,
                "hybrid": True,
                "hybrid_l1_protocol": "size_multiscale",
                "ode_steps": 4,
                "cfg_w": 1.0,
                "schedule": [
                    {"count": 1, "temperature": 0.8, "top_k": 5, "tau": 0.5},
                    {"count": 1, "temperature": 1.5, "top_k": 10, "tau": 1.0},
                ],
            }
            out_hyb = generate(hyb_cfg)
            with np.load(out_hyb / "candidates.npz") as data:
                self.assertEqual(data["prop"].shape, (2, 2, 6))
                self.assertTrue(np.isfinite(data["prop"]).all())
            self.assertEqual(evaluate(hyb_cfg)["candidate_count"], 4)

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
