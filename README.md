# `scftune` — Universal Trajectory-Aware Bayesian Optimisation for DFT SCF Mixing

[![CI](https://github.com/medmo13/scftune/actions/workflows/ci.yml/badge.svg)](https://github.com/medmo13/scftune/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/medmo13/scftune/blob/main/LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)

`scftune` is a code-agnostic Python package and CLI that tunes self-consistent field (SCF) charge-mixing and DIIS hyperparameters across periodic and molecular DFT codes using **Hyperopt TPE** Bayesian optimisation with a **trajectory-aware Smooth-Log objective**.

Instead of minimising raw iteration counts blindly—which often selects aggressive step parameters that trigger large energy or charge-density spikes—`scftune` jointly minimises SCF iteration count ($N_{\mathrm{SCF}}$), upward jumps in energy difference ($\log_{10}|\Delta E|$), upward jumps in the charge-density/orbital-gradient residual ($\log_{10}\mathrm{rms}_c$), and deviation from smooth log-linear decay.

---

## Supported DFT Backends (`--backend auto`)

| Backend | Solver / Package | Tuned Parameters | Log / Trace Parsed |
|---|---|---|---|
| `vasp` | **VASP** (`vasp_std`) | `IMIX`, `LMIXTAU`, `NELMDL`, `AMIX`, `BMIX`, `AMIN`, `WC`, `MIXPRE`, `MAXMIX` | `OSZICAR` + `OUTCAR` |
| `qe` | **Quantum ESPRESSO** (`pw.x`) | `mixing_mode` (`plain`, `TF`, `local-TF`), `mixing_beta`, `mixing_ndim`, `diagonalization` | `pw.x` stdout (`iteration #`, `Ry`) |
| `pyscf` | **PySCF** (`RKS` / `UKS`) | `diis_method` (`CDIIS`, `EDIIS`, `ADIIS`), `diis_space`, `diis_start_cycle`, `damp`, `level_shift` | Live SCF `callback` |
| `abinit` | **ABINIT** (`abinit`) | `iscf`, `diemac`, `diemix`, `npulayit`, `iprcel` | `ETOT` rows + status |
| `cp2k` | **CP2K** (`cp2k.ssmp`) | `METHOD` (Broyden/Pulay/Kerker/Direct), `ALPHA`, `BETA`, `NBUFFER`, `NSKIP` | CP2K SCF step table |

Check which solvers are available locally:

```bash
scftune backends
```

---

## Installation

Install directly from GitHub via `pip`:

```bash
pip install "git+https://github.com/medmo13/scftune.git"
```

Include PySCF support or development tools:

```bash
pip install "git+https://github.com/medmo13/scftune.git#egg=scftune[pyscf]"
```

Or clone and install in editable mode:

```bash
git clone https://github.com/medmo13/scftune.git
cd scftune
pip install -e ".[dev,pyscf]"
```

---

## Quickstart

### 1. Command-line interface (`scftune`)

Auto-detect the DFT code inside a working directory and run Smooth-Log BO:

```bash
# Quantum ESPRESSO (auto-detects scf.in)
scftune run --work-dir ./qe_job --backend auto --max-evals 15 --max-steps 40

# VASP (auto-detects INCAR / INCAR_in)
scftune run --work-dir ./vasp_job --backend auto --max-evals 30 --max-steps 40 \
  --metagga TPSS --cmd "mpirun -np 16 vasp_std"

# PySCF (auto-detects pyscf.json; runs in-process without external launch script)
scftune run --work-dir ./pyscf_job --backend auto --max-evals 15 --max-steps 40
```

Outputs (`trials.csv`, `best_params.json`, and `INCAR.best` / `scf.in.best` / `pyscf.best.json` / `scf.abi.best` / `scf.inp.best`) are written cleanly to `--output-dir` (default: `<work-dir>/scftune_out`).

Inspect an existing log trajectory or audit a VASP `OUTCAR`:

```bash
scftune analyze OSZICAR --backend vasp --max-steps 100
scftune analyze scf.out --backend qe --max-steps 40
scftune verify OUTCAR --metagga TPSS --species C --imix 4
```

### 2. Python API

```python
from scftune import compute_trajectory_metrics, optimize_mixing, parse_oszicar

rows = parse_oszicar("OSZICAR")
metrics = compute_trajectory_metrics(rows)
print(metrics)  # {'p_up_de': ..., 'p_up_rmsc': ..., 'rmse_lin': ..., 'tail_log_de': ...}

best = optimize_mixing(
    work_dir="./qe_job",
    backend="auto",
    mode="smooth_log",
    max_evals=15,
    nelm=40,
    cmd="pw.x -in scf.in",
)
print(best["backend"], best["params"], best["sci_steps"], best["p_up_de"])
```

---

## Smooth-Log Objective & Live Cross-Code Verification

For converged trials verified cleanly by the active backend, `scftune` minimises:

$$L_{\mathrm{smooth}} = N_{\mathrm{SCF}} + 4.0 \min\bigl(15,\, P_{\uparrow}(|\Delta E|)\bigr) + 2.0 \min\bigl(10,\, P_{\uparrow}(\mathrm{rms}_c)\bigr) + 2.0 \min\bigl(5,\, \mathrm{RMSE}_{\mathrm{lin}}\bigr)$$

where $P_{\uparrow}(|\Delta E|)$ and $P_{\uparrow}(\mathrm{rms}_c)$ sum upward decade excursions along the SCF trajectory and $\mathrm{RMSE}_{\mathrm{lin}}$ measures deviation from ideal log-linear decay. Unconverged runs receive a smooth continuous penalty shaped by the final 5-step median residual gap $\log_{10}|\Delta E_{\mathrm{tail}}|$ so TPE retains gradient signal across `max_steps` boundaries.

### Verified Live Local Demonstrations (`v0.2.0`)

| Code | System & Functional | Baseline | `scftune` Smooth-Log Best | Trajectory Change |
|---|---|---|---|---|
| **Quantum ESPRESSO** (`pw.x` 6.7) | FCC Cu metal (`Cu.pbe-kjpaw.UPF`, `4×4×4`, 10 evals) | `11` steps (`plain`, `β=0.70`), $P_\uparrow(\|\Delta E\|)=1.11$, $P_\uparrow(\mathrm{rms}_c)=1.67$ | **`9` steps** (`local-TF`, `β=0.58`, `ndim=4`) | **`-18%` steps, strict zero oscillation** ($P_\uparrow=0.00$, $\|\Delta E_{\mathrm{final}}\|=2.7\times 10^{-7}$ eV) |
| **PySCF** (`2.15.1`) | `BN` (`RKS r2SCAN/def2-svp`, 12 evals) | `11` steps (`CDIIS`, `damp=0`), $E = -2156.608521$ eV | `14` steps (`CDIIS`, `space=4`, `damp=0.10`, `level_shift=0.05`) | Ground state matched to $3.2\times 10^{-6}$ eV; `EDIIS`/`ADIIS` systematically slower |
| **PySCF** (`2.15.1`) | Open-shell `Cr2` (`UKS r2SCAN/def2-svp`, `2.0 Å`, 12 evals) | `13` steps ($E = -56829.171$ eV), $P_\uparrow=1.20$ | `14` steps ($P_\uparrow=0.00$, `level_shift=0.35`, `damp=0.60`) | Converged monotonically to an excited broken-symmetry branch ($+1.495$ eV) — demonstrating why `level_shift` must stay constrained on multi-reference dimers |

Curated VASP benchmark tables (36-case HPC search, controlled Smooth-Log vs. SCI-only A/B summary, and 19-case meta-GGA default stress test) are stored under `benchmarks/`:
- `benchmarks/bo_best_params.csv`
- `benchmarks/ab_summary.csv`
- `benchmarks/screen_results.csv`

**Solver licence notice:** No proprietary DFT executables or PAW `POTCAR` files are included in this repository. Users must supply their own licensed VASP installation where using the `vasp` backend.

---

## Citation

If you use `scftune` in published work, please cite `CITATION.cff`:

```bibtex
@software{benaissa2026scftune,
  author       = {Benaissa, Mohammed},
  title        = {{scftune}: Universal trajectory-aware Bayesian optimisation for DFT SCF charge mixing},
  year         = {2026},
  version      = {0.2.0},
  url          = {https://github.com/medmo13/scftune},
  license      = {MIT}
}
```
