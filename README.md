<p align="center">
  <img src="docs/assets/scftune_banner.svg" alt="SCFTUNE" width="100%"/>
</p>

<p align="center">
[![CI](https://github.com/medmo13/scftune/actions/workflows/ci.yml/badge.svg)](https://github.com/medmo13/scftune/actions/workflows/ci.yml)
[![Documentation](https://img.shields.io/badge/Docs-MkDocs_Material-indigo?logo=materialformkdocs)](https://medmo13.github.io/scftune/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25308793.svg)](https://doi.org/10.5281/zenodo.25308793)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
</p>

<p align="center"><strong>[Documentation Site](https://medmo13.github.io/scftune/) · [GitHub Wiki](https://github.com/medmo13/scftune/wiki) · [Installation](#installation) · [Quickstart](#quickstart) · [Verification](#verification) · [Citation](#citation)</strong></p>

---

## Overview

`scftune` is a code-agnostic Python package and CLI that optimises self-consistent field (SCF) charge-mixing, damping, preconditioning, and initial-guess hyperparameters across periodic and molecular DFT solvers using **Hyperopt TPE** Bayesian optimisation.

To avoid false speed-ups from premature or broken-symmetry solutions, `scftune v0.2.1` combines **five trajectory-aware objective modes** (`smooth_log`, `zero_osc`, `sci_only`, `wall_time`, `hybrid`), four **presets** (`default`, `hybrid`, `slab`, `magnetic`), **TPE or random search** (`--sampler tpe|random`, `--n-startup-jobs`), automatic **Trial-0 default baseline benchmarking**, and a **strict ground-state energy-consistency guard** (`--energy-tol`, default `1e-3 eV`) that penalises excited or higher-energy electronic states.

## Key Capabilities

| Backend (`--backend auto`) | Solver / Package | Tuned Parameters | Log / Trace Parsed |
|---|---|---|---|
| `vasp` | **VASP** (`vasp_std`) | `IMIX`, `LMIXTAU`, `NELMDL`, `AMIX`, `BMIX`, `AMIN`, `WC`, `MIXPRE`, `MAXMIX` | `OSZICAR` + `OUTCAR` |
| `qe` | **Quantum ESPRESSO** (`pw.x`) | `mixing_mode` (`plain`, `TF`, `local-TF`), `mixing_beta`, `mixing_ndim`, `diagonalization` | `pw.x` stdout (`iteration #`, `Ry`) |
| `pyscf` | **PySCF** (`RKS` / `UKS`) | `init_guess`, `diis_method` (`CDIIS`, `ADIIS`, `EDIIS`), `diis_space`, `diis_start_cycle`, `diis_damp`, `damp`, `level_shift` | Live SCF `callback` |
| `abinit` | **ABINIT** (`abinit`) | `iscf`, `diemac`, `diemix`, `npulayit`, `iprcel` | `ETOT` rows + status |
| `cp2k` | **CP2K** (`cp2k.ssmp`) | `METHOD`, `ALPHA`, `BETA`, `NBUFFER`, `NSKIP` | CP2K SCF step table |
| `siesta` | **SIESTA** (`siesta`) | `DM.MixingWeight`, `DM.NumberPulay`, `DM.NumberBroyden`, `DM.NumberKick`, `DM.KickMixingWeight` | `scf:`/`iscf` rows (`E_KS`, `dDmax`) |
| `gpaw` | **GPAW** (user `gpaw_trial.py`) | `mixer`, `beta`, `nmaxold`, `weight`, `eigensolver` | `iter:` rows |
| `orca` | **ORCA** (`orca`) | `DIISMaxEq`, `DampFac`, `DampErr`, `LevelShift`, `ShiftErr`, `DIISStart` | `SCF ITERATIONS` table |

> **Note on `gpaw`:** The `gpaw` backend writes `gpaw_trial.json` and parses `gpaw.out`/`scf.out`, and expects a user-supplied `gpaw_trial.py` script (or custom `--cmd`) to execute GPAW.
>
> **Note on Python compatibility:** `pyproject.toml` declares `requires-python = ">=3.10"` and CI tests Python 3.10–3.12 (`ruff target-version = "py310"`). Core modules include `from __future__ import annotations` and `typing` compatibility imports for older syntax (Python 3.8/3.9), though those versions are not tested in CI.

## Installation

```bash
pip install "git+https://github.com/medmo13/scftune.git"
# Optional PySCF or development extras:
pip install "git+https://github.com/medmo13/scftune.git#egg=scftune[pyscf]"
```

From a local clone:

```bash
git clone https://github.com/medmo13/scftune.git
cd scftune
pip install -e ".[dev,pyscf]"
```

## Quickstart

```bash
# Quantum ESPRESSO (auto-detects scf.in, runs Trial-0 baseline + 40 TPE trials)
scftune run --work-dir ./qe_job --backend auto --objective smooth_log --max-evals 40 --n-startup-jobs 20 --max-steps 40

# Random search ablation baseline with preset weights and custom EDIFF target
scftune run --work-dir ./vasp_job --backend auto --sampler random --preset magnetic --ediff 1e-6 \
  --max-evals 40 --max-steps 40 --metagga TPSS --cmd "mpirun -np 16 vasp_std"

# Inspect installed backends or analyse an existing SCF log
scftune backends
scftune analyze OSZICAR --backend vasp --max-steps 100 --ediff 1e-6
```

```python
from scftune import compute_trajectory_metrics, optimize_mixing, parse_oszicar

metrics = compute_trajectory_metrics(parse_oszicar("OSZICAR"))
best = optimize_mixing(
    work_dir="./qe_job",
    backend="auto",
    mode="smooth_log",
    max_evals=15,
    nelm=40,
    eval_baseline=True,
    energy_tol_ev=1.0e-3,
    cmd="pw.x -in scf.in",
)
print(best["sci_steps"], best["sci_reduction_pct"], best["delta_energy_ev"], best["params"])
```

## Verification

```bash
ruff check .
pytest -q
```

Curated VASP benchmark tables (`bo_best_params.csv`, `ab_summary.csv`, `screen_results.csv`) are included under `benchmarks/`. Proprietary DFT executables and PAW `POTCAR` files are not distributed.

## Documentation

- **[Documentation Site](https://medmo13.github.io/scftune/)** — Objective definitions, CLI/Python API, and live Quantum ESPRESSO & PySCF benchmarks
- **[GitHub Wiki](https://github.com/medmo13/scftune/wiki)** — Quick-reference guide
- **[Contributing Guide](CONTRIBUTING.md)** — Lint and `pytest` requirements

## Citation

```bibtex
@software{benaissa2026scftune,
  author  = {Benaissa, Mohammed},
  title   = {{scftune}: Universal multi-objective Bayesian optimisation for DFT SCF charge mixing},
  year    = {2026},
  version = {0.2.1},
  doi     = {10.5281/zenodo.25308793},
  url     = {https://github.com/medmo13/scftune},
  license = {MIT}
}
```

## License

Distributed under the **MIT License**. See [LICENSE](LICENSE).
