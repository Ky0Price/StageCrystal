import io
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import yaml

from stagecrystal.cli import main
from stagecrystal.config import load_config, save_config


CONFIG = Path(__file__).resolve().parents[1] / "configs"


class ConfigTests(TestCase):
    def test_every_preset(self):
        paths = list(CONFIG.rglob("*.yaml"))
        self.assertGreaterEqual(len(paths), 8)
        for path in paths:
            with self.subTest(path=path):
                cfg = load_config(path)
                self.assertNotIn("extends", cfg)
                self.assertEqual(cfg["runtime"]["device"], "auto")
                self.assertIs(cfg["evaluation"]["allow_subset"], False)

    def test_cli(self):
        output = io.StringIO()
        with redirect_stdout(output):
            main(["inspect-config", "--config", str(CONFIG / "scaling/mp20_lat_L.yaml"),
                  "--set", "training.lr=4e-5", "--set", "lattice.use_film=false",
                  "--set", "data.bucket_edges=[2, 9]"])
        cfg = yaml.safe_load(output.getvalue())
        self.assertEqual(cfg["training"]["lr"], 4e-5)
        self.assertIs(cfg["lattice"]["use_film"], False)
        self.assertEqual(cfg["data"]["bucket_edges"], [2, 9])
        self.assertEqual(cfg["lattice"]["d_model"], 512)

    def test_roundtrip_and_cycle(self):
        with TemporaryDirectory() as directory:
            cfg = load_config(CONFIG / "mp20_65m_eval.yaml")
            save_config(cfg, directory)
            path = Path(directory) / "resolved_config.yaml"
            self.assertEqual(load_config(path), cfg)
            path.write_text("extends: resolved_config.yaml", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(path)
