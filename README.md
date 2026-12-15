# `scftune` — Trajectory-Aware Bayesian Optimisation for VASP Meta-GGA Charge Mixing

[![CI](https://github.com/medmo13/scftune/actions/workflows/ci.yml/badge.svg)](https://github.com/medmo13/scftune/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/medmo13/scftune/blob/main/LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)

`scftune` tunes VASP self-consistent field (SCF) charge-mixing hyperparameters using **Tree-structured Parzen Estimator (Hyperopt TPE)** Bayesian optimisation with a **trajectory-aware Smooth-Log objective**.

Instead of minimising raw iteration counts blindly—which often accepts violent step-to-step energy and density spikes—`scftune` jointly minimises SCF iteration count (`SCI`), upward jumps in energy difference ($\log_{10}|\Delta E|$), upward jumps in the charge-density residual ($\log_{10}\mathrm{rms}(c)$), and deviations from smooth log-linear convergence, while shaping non-converged trials by their tail residual.

---

## Installation

Install directly from GitHub via `pip`:

```bash
pip install "git+https://github.com/medmo13/scftune.git"
```

Or clone and install in editable development mode:

```bash
git clone https://github.com/medmo13/scftune.git
cd scftune
pip install -e ".[dev]"
```

---

## Quickstart

### 1. Command-line interface (`scftune`)

Inspect the oscillation metrics and Smooth-Log loss of an existing VASP `OSZICAR`:

```bash
scftune analyze OSZICAR --nelm 100
```

Verify an `OUTCAR` header against expected functional, ordered PAW species, and `IMIX`:

```bash
scftune verify OUTCAR --metagga TPSS --species C --imix 4
```

Run a Smooth-Log Bayesian optimisation inside a prepared VASP working directory (`INCAR` / `INCAR_in`, `POSCAR`, `KPOINTS`, `POTCAR`):

```bash
scftune run \
  --work-dir ./vasp_job \
  --objective smooth_log \
  --max-evals 30 \
  --nelm 40 \
  --metagga TPSS \
  --vasp-cmd "mpirun -np 16 vasp_std"
```

Outputs (`trials.csv`, `best_params.json`, `INCAR.best`) are saved cleanly to `--output-dir` (default: `./vasp_job/scftune_out`).

### 2. Python API

```python
from scftune import compute_trajectory_metrics, optimize_mixing, parse_oszicar

rows = parse_oszicar("OSZICAR")
metrics = compute_trajectory_metrics(rows)
print(metrics)  # {'p_up_de': ..., 'p_up_rmsc': ..., 'rmse_lin': ..., 'tail_log_de': ...}

best = optimize_mixing(
    work_dir="./vasp_job",
    mode="smooth_log",
    max_evals=30,
    nelm=40,
    metagga="TPSS",
    vasp_cmd="vasp_std",
)
print(best["params"], best["sci_dav"], best["p_up_de"])
```

---

## Smooth-Log Objective & Conditional Search Space

For converged trials verified cleanly via `OUTCAR`, `scftune` minimises:

$$L_{\mathrm{smooth}} = N_{\mathrm{SCF}} + 4.0 \min\bigl(15,\, P_{\uparrow}(|\Delta E|)\bigr) + 2.0 \min\bigl(10,\, P_{\uparrow}(\mathrm{rms}_c)\bigr) + 2.0 \min\bigl(5,\, \mathrm{RMSE}_{\mathrm{lin}}\bigr)$$

where $P_{\uparrow}(|\Delta E|)$ and $P_{\uparrow}(\mathrm{rms}_c)$ sum upward decade excursions along the SCF trajectory and $\mathrm{RMSE}_{\mathrm{lin}}$ measures deviation from ideal log-linear decay. Unconverged runs receive a smooth continuous penalty based on the final 5-step median residual gap $\log_{10}|\Delta E_{\mathrm{tail}}|$ so TPE retains gradient signal across `NELM` boundaries.

| Parameter | Search Space | Condition |
|---|---|---|
| `IMIX` | `{1 (Kerker), 2 (Tchebycheff), 4 (Broyden/Pulay)}` | Unconditional |
| `LMIXTAU` | `{.FALSE., .TRUE.}` | Unconditional |
| `NELMDL` | `{-5, -4, -3, -2}` | Unconditional |
| `AMIX` | `[0.001, 2.000]` (step `0.001`) | Unconditional |
| `BMIX` | `[0.001, 2.000]` (step `0.001`) | Unconditional |
| `AMIN` | `[0.001, 2.000]` (step `0.001`) | Active for `IMIX` in `{2, 4}` |
| `WC` | `[0, 999]` (integer) | Active for `IMIX = 4` |
| `MIXPRE` | `{0, 1, 2}` | Active for `IMIX = 4` |
| `MAXMIX` | `[-200, 200]` (integer) | Active for `IMIX = 4` |

---

## Benchmarks & Licensing Note

Curated benchmark CSV datasets from the accompanying study are included under `benchmarks/`:
- `benchmarks/bo_best_params.csv`: 36-case HPC BO optima across primitive and expanded-lattice meta-GGA systems.
- `benchmarks/ab_summary.csv`: Controlled Smooth-Log vs. SCI-only A/B verification summary (`NELM = 100`).
- `benchmarks/screen_results.csv`: 19-case meta-GGA default convergence stress test.

**VASP licence notice:** Neither the VASP executable nor PAW `POTCAR` files are included in this repository; users must supply their own licensed VASP installation and potentials.

---

## Citation

If you use `scftune` in published work, please cite `CITATION.cff`:

```bibtex
@software{benaissa2026scftune,
  author       = {Benaissa, Mohammed},
  title        = {{scftune}: Trajectory-aware Bayesian optimisation for VASP meta-GGA charge mixing},
  year         = {2026},
  version      = {0.1.0},
  url          = {https://github.com/medmo13/scftune},
  license      = {MIT}
}
```
