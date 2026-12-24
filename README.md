# StageCrystal

[![arXiv](https://img.shields.io/badge/arXiv-2612.33361-b31b1b.svg)](https://arxiv.org/abs/2612.33361)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-%E2%89%A53.10-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-%E2%89%A52.4-ee4c2c.svg)](https://pytorch.org/)

Official implementation of **StageCrystal: A Staged Generative Framework for Crystal Structure Prediction and Inverse Design** ([arXiv:2612.33361](https://arxiv.org/abs/2612.33361)).

StageCrystal decouples periodic crystal generation into conditionally linked **chemical composition**, **lattice parameter**, and **fractional coordinate** modules connected by feature-wise linear modulation (FiLM) and cross-attention, supporting modular single-stage upgrades across tasks:

- **MP-20 Crystal Structure Prediction (CSP)**:
  - **StageCrystal (L1-FiLM baseline)**: 65.42 M parameters (26.68 M lattice + 38.74 M coordinate), with uniform and size-adaptive multi-scale lattice perturbation.
  - **StageCrystal-Flow**: 68.10 M parameters (29.36 M log-Euclidean $\mathrm{SPD}(3)$ conditional flow-matching lattice head + 38.74 M coordinate decoder with zero-retraining FP64 SWA), achieving **82.18% ± 0.12% MR@20** and **62.26% MR@1** on MP-20.
  - **StageCrystal-Hybrid**: 94.78 M modular dual-lattice complementarity configuration combining 10 flow-matching lattices and 10 L1-FiLM lattices under the same 20-candidate budget (**83.64% MR@20**).
- **3.0 eV Wide-Band-Gap Inverse Design (Alex-MP-20)**:
  - **StageCrystal (3-stage)**: 41.89 M parameters (6.47 M composition + 26.68 M FiLM lattice + 8.74 M cross-attention coordinate), achieving **6.3%** stability-, novelty-, and DFT-verified target yield, including `w/o FiLM` and `prefix` ablation presets.

## Environment & Installation

Requires **Python ≥ 3.10** and **PyTorch ≥ 2.4** (CPU or CUDA). Install PyTorch matching your CUDA toolkit first, then install StageCrystal from the repository root:

```bash
python -m pip install -e ".[test]"
```

Verify the installation and run the test suite:

```bash
stagecrystal inspect-config --config configs/mp20_flow_eval.yaml
python -m pytest -v tests
```

Core dependencies (installed automatically via `pyproject.toml`): `torch>=2.4`, `numpy`, `PyYAML>=6`, `ase`, `pymatgen`, `spglib>=2.5`, `networkx`, and `sympy`.

## Usage

### 1. Data Preparation

Prepare DiffCSP-formatted CSV files under `data/raw_diffcsp/{train,val,test}.csv` (columns `material_id,cif`; for band-gap inverse design, include the target column `dft_band_gap` under the configured raw directory):

```bash
# MP-20 CSP preprocessing (Niggli reduction + ESG ordering)
stagecrystal prep --config configs/base.yaml --set runtime.num_workers=4

# Alex-MP-20 band-gap preprocessing
stagecrystal prep --config configs/bandgap/base.yaml --set runtime.num_workers=4
```

Preprocessing generates `train.npz`, `val.npz`, `diag.npy` (2,000 atom-count-stratified validation indices), `test_input.npz` (atomic numbers only, zero target leakage), and `test_ref.traj`.

### 2. MP-20 CSP: StageCrystal-Flow (Recommended)

Train the log-Euclidean $\mathrm{SPD}(3)$ conditional flow-matching lattice head and the causal coordinate decoder independently, apply zero-retraining FP64 SWA to saved coordinate checkpoints, then generate and evaluate:

```bash
# Train SPD(3) flow-matching lattice module (29.36 M; EMA selected on validation shape proxy)
stagecrystal train-lattice --config configs/mp20_flow_lattice.yaml

# Train causal coordinate decoder (38.74 M; saves ep100.pt, ep140.pt, ep170.pt)
stagecrystal train-coord --config configs/mp20_65m_coord.yaml

# Zero-retraining FP64 SWA over saved coordinate checkpoints
stagecrystal swa \
  --inputs checkpoints/M2_B3_anchor50/ep100.pt checkpoints/M2_B3_anchor50/ep140.pt checkpoints/M2_B3_anchor50/ep170.pt \
  --output checkpoints/M2_B3_anchor50/coord_swa_100_140_170.pt

# 20-candidate CSP generation & strict StructureMatcher evaluation (size-adaptive prior ladder)
stagecrystal generate --config configs/mp20_flow_eval.yaml
stagecrystal eval --config configs/mp20_flow_eval.yaml --set runtime.num_workers=4

# Single-candidate deterministic greedy decoding (y0 = 0)
stagecrystal generate --config configs/mp20_flow_eval.yaml --set generation.protocol=greedy
stagecrystal eval --config configs/mp20_flow_eval.yaml --set generation.protocol=greedy --set runtime.num_workers=4
```

### 3. MP-20 CSP: L1-FiLM Baseline & StageCrystal-Hybrid

```bash
# Train L1-FiLM regression lattice module (26.68 M)
stagecrystal train-lattice --config configs/mp20_65m_lattice.yaml

# Evaluate L1-FiLM baseline (uniform or size-adaptive multi-scale sigma perturbation)
stagecrystal generate --config configs/mp20_65m_eval.yaml --set generation.protocol=size_multiscale
stagecrystal eval --config configs/mp20_65m_eval.yaml --set generation.protocol=size_multiscale --set runtime.num_workers=4

# Evaluate StageCrystal-Hybrid (10 flow lattices + 10 L1-FiLM lattices, shared SWA coordinate decoder)
stagecrystal generate --config configs/mp20_hybrid_eval.yaml
stagecrystal eval --config configs/mp20_hybrid_eval.yaml --set runtime.num_workers=4
```

To point generation at custom checkpoints, override paths via `--set`:

```bash
stagecrystal generate --config configs/mp20_flow_eval.yaml \
  --set generation.lattice_checkpoint=path/to/best_flow.pt \
  --set generation.coord_checkpoint=path/to/coord_swa.pt
```

### 4. Band-Gap-Guided Inverse Design (3.0 eV)

Train the three property-conditioned modules independently and run end-to-end sampling (exports both `candidates.npz` and an ASE `generated.traj` for MatterSim relaxation, SUN screening, and VASP DFT verification):

```bash
stagecrystal train-composition --config configs/bandgap/composition.yaml
stagecrystal train-lattice --config configs/bandgap/lattice.yaml
stagecrystal train-coord --config configs/bandgap/coord.yaml
stagecrystal generate-inverse --config configs/bandgap/generate_3ev.yaml
```

Ablation presets for band-gap inverse design are provided in `configs/bandgap/generate_3ev_no_film.yaml` (without lattice FiLM) and `configs/bandgap/generate_3ev_prefix.yaml` (prefix conditioning instead of cross-attention).

## Presets & Configuration

YAML presets inherit recursively via `extends` and support nested command-line overrides via repeatable `--set key=value` flags.

| Task / Stage | Preset | Parameters | Config (under `configs/`) |
|---|---|---:|---|
| MP-20 Lattice | `SPD(3)` Flow (main) | 29,360,262 | `mp20_flow_lattice.yaml` |
| MP-20 Lattice | `SPD(3)` Flow (compact) | 26,323,334 | `mp20_flow_lattice_compact.yaml` |
| MP-20 Lattice | L1-FiLM (`Lat_Base`) | 26,682,246 | `mp20_65m_lattice.yaml` |
| MP-20 Lattice | L1 w/o FiLM ablation | 17,973,126 | `ablation/mp20_no_film_lattice.yaml` |
| MP-20 Lattice | Scaling (`Lat_S` / `Lat_L`) | 7.45 M / 51.80 M | `scaling/mp20_lat_{S,L}.yaml` |
| MP-20 Coordinate | `Coord_Base` | 38,741,640 | `mp20_65m_coord.yaml` |
| MP-20 Coordinate | Scaling (`XS` / `S` / `L` / `XL`) | 6.64 M – 175.04 M | `scaling/mp20_coord_{XS,S,L,XL}.yaml` |
| Band-Gap Composition | 1D property-conditioned | 6,469,753 | `bandgap/composition.yaml` |
| Band-Gap Lattice | 1D cond (FiLM / w/o FiLM) | 26.68 M / 17.97 M | `bandgap/lattice{,_no_film}.yaml` |
| Band-Gap Coordinate | Cross-attention / prefix | 8.74 M / 6.70 M | `bandgap/coord{,_prefix}.yaml` |

CSP evaluation applies strict geometric validity (`volume > 0.1 Å³`, minimum periodic separation `≥ 0.5 Å` including self-images) followed by `pymatgen.analysis.structure_matcher.StructureMatcher(ltol=0.3, stol=0.5, angle_tol=10, allow_subset=False)`.

## Citation

If you find StageCrystal useful in your research, please cite:

```bibtex
@article{wan2026stagecrystal,
  title={StageCrystal: A Staged Generative Framework for Crystal Structure Prediction and Inverse Design},
  author={Wan, Jiaqi and Zhang, Zhennan and Zhang, Haoting and Wang, Junjie and Sun, Jian},
  journal={arXiv preprint arXiv:2612.33361},
  year={2026},
  url={https://arxiv.org/abs/2612.33361}
}
```

## License

This project is released under the [MIT License](LICENSE).
