import hashlib
import io
import os
from pathlib import Path
import tarfile
from unittest import TestCase

import torch

from stagecrystal.config import load_config
from stagecrystal.inference.decoder import Decoder
from stagecrystal.models.composition import build_composition_sequence, parse_composition_tokens
from stagecrystal.models.factory import (
    build_composition, build_coord, build_lattice, count_parameters, load_checkpoint_weights,
)
from stagecrystal.models.lattice_flow import params_to_voigt_logg, verify_spd_roundtrip, voigt_logg_to_params
from stagecrystal.training.swa import average_checkpoints


CONFIG = Path(__file__).resolve().parents[1] / "configs"


def tiny():
    cfg = load_config(CONFIG / "mp20_65m_coord.yaml")
    cfg["coord"].update(d_model=32, n_layer=2, n_head=4, d_head=8, d_ff=64,
                        max_length=16, num_bins=17, num_elements=20)
    return build_coord(cfg)


class ModelTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_counts(self):
        presets = [
            ("scaling/mp20_lat_S", build_lattice, 7451718),
            ("mp20_65m_lattice", build_lattice, 26682246),
            ("mp20_flow_lattice", build_lattice, 29360262),
            ("mp20_flow_lattice_compact", build_lattice, 26323334),
            ("ablation/mp20_no_film_lattice", build_lattice, 17973126),
            ("scaling/mp20_lat_L", build_lattice, 51801606),
            ("scaling/mp20_coord_XS", build_coord, 6639484),
            ("scaling/mp20_coord_S", build_coord, 18328066),
            ("mp20_65m_coord", build_coord, 38741640),
            ("scaling/mp20_coord_L", build_coord, 127772052),
            ("scaling/mp20_coord_XL", build_coord, 175039398),
            ("bandgap/composition", build_composition, 6469753),
            ("bandgap/lattice", build_lattice, 26683398),
            ("bandgap/lattice_no_film", build_lattice, 17974278),
            ("bandgap/coord", build_coord, 8743292),
            ("bandgap/coord_prefix", build_coord, 6695548),
        ]
        for name, builder, count in presets:
            with self.subTest(name=name):
                cfg = load_config(CONFIG / f"{name}.yaml")
                model = builder(cfg)
                self.assertEqual(count_parameters(model), count)
                if builder == build_coord:
                    for module in model.modules():
                        if isinstance(module, torch.nn.Dropout):
                            self.assertEqual(module.p, cfg["coord"]["dropout"])
                        if isinstance(module, torch.nn.MultiheadAttention):
                            self.assertEqual(module.dropout, cfg["coord"]["dropout"])
                del model

    def test_bandgap_modules_and_parity(self):
        torch.manual_seed(7)
        # Composition decoder forward/loss/generate/parse
        comp_cfg = load_config(CONFIG / "bandgap/composition.yaml")
        comp_cfg["composition"].update(d_model=16, nhead=2, num_layers=1, dim_feedforward=32, max_atoms=6)
        comp = build_composition(comp_cfg).eval()
        z = torch.tensor([[3, 8, 0], [11, 17, 8]])
        lengths = torch.tensor([2, 3])
        cond = torch.tensor([[3.0], [2.5]])
        seq = build_composition_sequence(z, lengths, comp.BOS, comp.EOS, comp.PAD)
        logits, loss = comp(seq, cond=cond, return_loss=True)
        self.assertEqual(logits.shape[:2], seq.shape)
        self.assertTrue(torch.isfinite(loss))
        gen = comp.generate(cond=cond, temperature=1.0, top_k=5, max_len=4)
        z_gen, gen_len = parse_composition_tokens(gen, comp.BOS, comp.EOS, comp.PAD, max_atoms=4)
        self.assertEqual(z_gen.size(0), 2)
        self.assertTrue((gen_len >= 1).all())

        # Cross-attention SATGPT with k_dim=1 and n_head * d_head != d_model (matches bandgap 256/8/64)
        coord_cfg = load_config(CONFIG / "bandgap/coord.yaml")
        coord_cfg["coord"].update(d_model=16, n_layer=2, n_head=4, d_head=8, d_ff=32, max_length=16, num_bins=17)
        model = build_coord(coord_cfg).eval()
        p = torch.randn(2, 6)
        dec = Decoder(model, z, p, use_cuda_graph=False, cond=cond)
        info = dec.check_parity(z, p, lengths, cond=cond)
        self.assertEqual(info["drift"], 0)
        self.assertLess(max(info["cache_max"], info["sdpa_max"]), 1e-5)

        # Prefix-conditioned SATGPT ablation (w/o cross-attention)
        pref_cfg = load_config(CONFIG / "bandgap/coord_prefix.yaml")
        pref_cfg["coord"].update(d_model=16, n_layer=2, n_head=4, d_head=8, d_ff=32, max_length=32, num_bins=17)
        pref = build_coord(pref_cfg)
        self.assertFalse(any("cross_attn" in k for k in pref.state_dict()))
        prev = torch.zeros(2, 9, dtype=torch.long)
        out = pref(z, p, prev, cond=cond, lengths=lengths)
        self.assertEqual(out.shape, (2, 9, 17))
        out.sum().backward()
        pref.eval()
        sampled = pref.sample_prefix(z, p, steps=9, temperature=0.8, top_k=5, cond=cond, lengths=lengths)
        self.assertEqual(sampled.shape, (2, 3, 3))

    def test_spd_flow_and_swa(self):
        torch.manual_seed(11)
        # Round-trip bijection accuracy on diverse valid unit cells
        cells = torch.tensor([
            [4.2, 4.2, 4.2, 90.0, 90.0, 90.0],
            [5.1, 6.3, 8.7, 74.5, 82.0, 108.3],
            [3.8, 3.8, 12.4, 90.0, 90.0, 120.0],
        ], dtype=torch.float32)
        voigt, err = verify_spd_roundtrip(cells, max_tol=1e-4)
        self.assertEqual(voigt.shape, (3, 6))
        self.assertLess(err, 1e-4)

        # Arbitrary Voigt vectors always map to strictly positive-definite cells
        rand_v = torch.randn(16, 6) * 2.0
        p_out = voigt_logg_to_params(rand_v)
        self.assertTrue(torch.isfinite(p_out).all())
        self.assertTrue((p_out[:, :3] > 0).all())
        self.assertTrue(((p_out[:, 3:] > 0) & (p_out[:, 3:] < 180)).all())
        rad = p_out[:, 3:] * (3.141592653589793 / 180.0)
        ca = torch.cos(rad)
        det_factor = 1.0 + 2.0 * ca[:, 0] * ca[:, 1] * ca[:, 2] - (ca ** 2).sum(dim=-1)
        self.assertTrue((det_factor > 0).all())

        # Tiny flow lattice forward, loss, and deterministic/stochastic sampling
        cfg = load_config(CONFIG / "mp20_flow_lattice.yaml")
        cfg["lattice"].update(max_atoms=4, d_cond=4, d_model=16, num_heads=2, num_layers=1,
                              dim_feedforward=32, film_hidden=8, n_flow_blocks=2, d_flow=16)
        flow = build_lattice(cfg)
        z = torch.tensor([[3, 8, 0, 0], [11, 17, 8, 0]])
        lengths = torch.tensor([2, 3])
        y1 = params_to_voigt_logg(cells[:2])
        loss = flow.flow_loss(z, lengths, y1, n_draws=2, p_uncond=0.5)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

        v_mean = y1.mean(dim=0, keepdim=True)
        v_std = y1.std(dim=0, keepdim=True).clamp(min=1e-4)
        greedy = flow.sample_lattices(z, lengths, v_mean, v_std, taus=[0.0], n_steps=4, batch_size=2)
        self.assertEqual(greedy.shape, (2, 1, 6))
        self.assertTrue((greedy[..., :3] > 0).all())

        # FP64 SWA averaging check
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp:
            m1, m2 = tiny(), tiny()
            p1, p2, pout = Path(tmp) / "c1.pt", Path(tmp) / "c2.pt", Path(tmp) / "swa.pt"
            torch.save({"raw": m1.state_dict()}, p1)
            torch.save({"state_dict": m2.state_dict()}, p2)
            avg = average_checkpoints([p1, p2], pout)
            self.assertTrue(pout.exists())
            key = next(k for k, v in avg.items() if v.is_floating_point())
            expected = ((m1.state_dict()[key].double() + m2.state_dict()[key].double()) / 2.0).to(avg[key].dtype)
            torch.testing.assert_close(avg[key], expected)

    def test_no_film(self):
        cfg = load_config(CONFIG / "ablation/mp20_no_film_lattice.yaml")
        model = build_lattice(cfg).eval()
        self.assertFalse(any("film" in key for key in model.state_dict()))
        z = torch.tensor([[1, 8, 0]])
        torch.testing.assert_close(model(z), model(z, cond=torch.randn(1, 1)))

    def test_sdpa_and_cached_feedback(self):
        torch.manual_seed(3)
        model = tiny().eval()
        z = torch.tensor([[1, 2, 0], [3, 4, 5]])
        p = torch.randn(2, 6)
        dec = Decoder(model, z, p, use_cuda_graph=True)
        for cell in (p, p + 1):
            info = dec.check_parity(z, cell, z.ne(0).sum(1))
            self.assertFalse(info["graph"])
            self.assertEqual(info["drift"], 0)
            self.assertLess(max(info["cache_max"], info["sdpa_max"]), 1e-5)
        with self.assertRaises(ValueError):
            dec.predict(0, torch.zeros(2, 1))
        x = dec.sample(z, p, 9, 0, 1, 5, pinned=True)
        self.assertTrue((x[:, 0] == 0).all())

    def test_sdpa_gradient(self):
        model = tiny()
        model.forward_sdpa(torch.tensor([[1, 2]]), torch.randn(1, 6),
                           torch.zeros(1, 6, dtype=torch.long)).sum().backward()
        for layer in model.layers:
            self.assertTrue(torch.isfinite(layer.attn.scale.grad))

    def test_import_formats(self):
        model = tiny()
        for key in ("weights", "state_dict", "raw", "model_state", "prop_model_state"):
            stream = io.BytesIO()
            torch.save({key: {"module." + k: v for k, v in model.state_dict().items()}}, stream)
            stream.seek(0)
            load_checkpoint_weights(tiny(), stream)
        bad = io.BytesIO()
        torch.save({"weights": {}}, bad)
        bad.seek(0)
        with self.assertRaises(RuntimeError):
            load_checkpoint_weights(model, bad)

    def test_finalized_checkpoints(self):
        root = Path(os.environ.get("STAGECRYSTAL_CHECKPOINTS", "bundle/checkpoints"))
        archive = root.parent.parent / "mp20_clean_base_ckpts.tar.gz"
        cfg = load_config(CONFIG / "mp20_65m_eval.yaml")
        records = [
            ("lat_new_opt/best_val_l1.pt", build_lattice,
             "903a7de3351bbf3057963a61af43cce10312d67b8cb1241cf44a75bfc7207fbf"),
            ("M2_B3_anchor50/ep170.pt", build_coord,
             "1d9f803b2627261bbb64ffb518be3dd7277e243be6fdf9bb36ee0bc219ac5d55"),
        ]
        if not archive.exists() and not all((root / name).exists() for name, _, _ in records):
            self.skipTest("Set STAGECRYSTAL_CHECKPOINTS to the original bundle checkpoint directory")
        for name, builder, expected in records:
            if (root / name).exists():
                raw = (root / name).read_bytes()
            else:
                with tarfile.open(archive) as tar:
                    raw = tar.extractfile("checkpoints/" + name).read()
            self.assertEqual(hashlib.sha256(raw).hexdigest(), expected)
            model = builder(cfg).eval()
            result = load_checkpoint_weights(model, io.BytesIO(raw))
            self.assertFalse(result.missing_keys or result.unexpected_keys)
            del model, raw
