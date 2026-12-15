# `scftune` — Universal Multi-Objective Bayesian Optimisation for DFT SCF Mixing

[![CI](https://github.com/medmo13/scftune/actions/workflows/ci.yml/badge.svg)](https://github.com/medmo13/scftune/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/medmo13/scftune/blob/main/LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)

`scftune` is a code-agnostic Python package and CLI that optimises self-consistent field (SCF) charge-mixing, damping, preconditioning, and initial-guess hyperparameters across periodic and molecular DFT codes using **Hyperopt TPE** Bayesian optimisation.

Built from first principles to avoid false convergence speed-ups, `scftune v0.3.0` enforces:
1. **Five selectable objective modes** (`smooth_log`, `sci_only`, `zero_osc`, `wall_time`, `hybrid`) with customisable penalty weights (`--w-up`, `--w-rmsc`, `--w-rmse`).
2. **Automatic Trial-0 baseline benchmarking** using each solver's standard default mixer settings, reporting exact step reductions (`sci_reduction_pct`), wall-time speedup, and energy agreement (`delta_energy_ev`).
3. **Strict ground-state energy-consistency guard** (`--energy-tol`, default `1e-3 eV`): any trial that converges to a higher-energy broken-symmetry or excited SCF state is automatically penalised and excluded from winner selection.

---

## Supported DFT Backends (`--backend auto`)

| Backend | Solver / Package | Tuned Parameters | Log / Trace Parsed |
|---|---|---|---|
| `vasp` | **VASP** (`vasp_std`) | `IMIX`, `LMIXTAU`, `NELMDL`, `AMIX`, `BMIX`, `AMIN`, `WC`, `MIXPRE`, `MAXMIX` | `OSZICAR` + `OUTCAR` |
| `qe` | **Quantum ESPRESSO** (`pw.x`) | `mixing_mode` (`plain`, `TF`, `local-TF`), `mixing_beta`, `mixing_ndim`, `diagonalization` | `pw.x` stdout (`iteration #`, `Ry`) |
| `pyscf` | **PySCF** (`RKS` / `UKS`) | `init_guess`, `diis_method` (`CDIIS`, `ADIIS`, `EDIIS`), `diis_space`, `diis_start_cycle`, `diis_damp`, `damp`, `level_shift` | Live SCF `callback` |
| `abinit` | **ABINIT** (`abinit`) | `iscf`, `diemac`, `diemix`, `npulayit`, `iprcel` | `ETOT` rows + status |
| `cp2k` | **CP2K** (`cp2k.ssmp`) | `METHOD` (Broyden/Pulay/Kerker/Direct), `ALPHA`, `BETA`, `NBUFFER`, `NSKIP` | CP2K SCF step table |

Check which solvers are installed on your machine:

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

```bash
# Quantum ESPRESSO (auto-detects scf.in, runs Trial-0 default baseline + 15 BO trials)
scftune run --work-dir ./qe_job --backend auto --objective smooth_log --max-evals 15 --max-steps 40

# VASP strict zero-oscillation mode
scftune run --work-dir ./vasp_job --backend auto --objective zero_osc --max-evals 30 --max-steps 40 \
  --metagga TPSS --cmd "mpirun -np 16 vasp_std"

# PySCF r2SCAN (auto-detects pyscf.json; wall_time or smooth_log with ground-state guard)
scftune run --work-dir ./pyscf_job --backend auto --objective smooth_log --max-evals 25 --max-steps 50
```

Outputs (`trials.csv`, `best_params.json`, and `INCAR.best` / `scf.in.best` / `pyscf.best.json` / `scf.abi.best` / `scf.inp.best`) are written cleanly to `--output-dir` (default: `<work-dir>/scftune_out`).

Inspect any SCF log trajectory or verify a VASP `OUTCAR`:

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

best = optimize_mixing(
    work_dir="./qe_job",
    backend="auto",
    mode="smooth_log",  # or "sci_only", "zero_osc", "wall_time", "hybrid"
    max_evals=15,
    nelm=40,
    eval_baseline=True,
    energy_tol_ev=1.0e-3,
    cmd="pw.x -in scf.in",
)
print(best["sci_steps"], best["sci_reduction_pct"], best["delta_energy_ev"], best["params"])
```

---

## Five Objective Modes (`--objective`)

For verified ground-state runs (`|E - E_min| <= energy_tol_ev`), `scftune` supports five objective functions:

| Mode | Formula (Converged & Verified Ground State) | Use Case |
|---|---|---|
| `smooth_log` | $N_{\mathrm{SCF}} + 4.0\min(15, P_\uparrow(\|\Delta E\|)) + 2.0\min(10, P_\uparrow(\mathrm{rms}_c)) + 2.0\min(5, \mathrm{RMSE}_{\mathrm{lin}})$ | Balanced iteration count + monotonic semilog convergence (default) |
| `zero_osc` | $N_{\mathrm{SCF}} + 10.0\min(15, P_\uparrow(\|\Delta E\|)) + 6.0\min(10, P_\uparrow(\mathrm{rms}_c)) + 2.0\min(5, \mathrm{RMSE}_{\mathrm{lin}})$ | Strict suppression of SCF energy and charge-density spikes |
| `sci_only` | $N_{\mathrm{SCF}}$ | Pure iteration count minimisation |
| `wall_time` | $t_{\mathrm{wall}}$ (s) | Fastest per-job runtime (captures diagonalisation & I/O cost) |
| `hybrid` | $t_{\mathrm{wall}} + 2.0\min(15, P_\uparrow(\|\Delta E\|)) + 1.0\min(10, P_\uparrow(\mathrm{rms}_c))$ | Fast runtime without re-introducing SCF instability |

Any unconverged trial is shaped continuously by its final 5-step median log residual $\log_{10}|\Delta E_{\mathrm{tail}}|$, while any converged trial landing in a higher-energy electronic state ($E > E_{\min} + \text{energy\_tol}$) receives penalty `250.0 + cost` and `wrong_state=True`.

---

## Verified Live Cross-Code Benchmarks (`v0.3.0`)

All results below were measured locally with Trial-0 automatic baseline benchmarking and the ground-state energy guard enabled:

| DFT Code | System & Setup | Trial-0 Baseline (Defaults) | `scftune` Smooth-Log Best | Ground-State Verification |
|---|---|---|---|---|
| **Quantum ESPRESSO** (`pw.x` 6.7) | Spin-polarised BCC Cr (`nspin=2`, `4×4×4`, 15 evals) | `13` steps (`13.54 s`, `plain`, `β=0.70`), $P_\uparrow(\mathrm{rms}_c)=0.27$ | **`10` steps (`-23.1%`)**, `11.30 s` (`-16.5%`), `local-TF`, `β=0.71`, `ndim=4` | Exact energy match (`|ΔE| = 0.00 eV`), **$P_\uparrow(\mathrm{rms}_c)=0.00$** |
| **Quantum ESPRESSO** (`pw.x` 6.7) | FCC Cu metal (`4×4×4`, `48 Ry`, 15 evals) | `10` steps (`4.69 s`), $P_\uparrow(\|\Delta E\|)=0.74$, $P_\uparrow(\mathrm{rms}_c)=1.59$ | **`10` steps**, `local-TF`, `β=0.58`, `ndim=4` | **`P_up(\|ΔE\|) = 0.00`**, $P_\uparrow(\mathrm{rms}_c): 1.59 \to 0.40$, $\|\Delta E\|=1.4\times 10^{-7}$ eV |
| **PySCF** (`2.15.1`) | Open-shell `Cr2` (`UKS r2SCAN/def2-svp`, `2.0 Å`, 25 evals) | `13` steps (`9.07 s`, `CDIIS`, `space=8`), $P_\uparrow(\|\Delta E\|)=1.20$ | **`12` steps (`-7.7%`)**, `7.89 s` (`-13.0%`), `CDIIS`, `space=19`, `damp=0.35`, `shift=0.05` | **`4.4×` smoother ($1.20 \to 0.27$)**, $\|\Delta E\|=2.0\times 10^{-8}$ eV; excited $+1.495$ eV branch rejected by guard |
| **PySCF** (`2.15.1`) | `BN` (`RKS r2SCAN/def2-svp`, 25 evals) | `11` steps (`1.60 s`), $P_\uparrow(\|\Delta E\|)=1.00$, loss `19.32` | `12` steps (`1.19 s`), `CDIIS`, `space=19`, `damp=0.35`, `shift=0.05` | **`6.2×` smoother ($1.00 \to 0.16$)**, loss `16.28`, $\|\Delta E\|=3.7\times 10^{-7}$ eV |

Curated VASP benchmark tables (36-case HPC search, controlled Smooth-Log vs. SCI-only A/B summary, and 19-case meta-GGA default stress test) are stored under `benchmarks/` (`bo_best_params.csv`, `ab_summary.csv`, `screen_results.csv`).

**Solver licence notice:** No proprietary DFT executables or PAW `POTCAR` files are included in this repository. Users must supply their own licensed VASP installation where using the `vasp` backend.

---

## Citation

If you use `scftune` in published work, please cite `CITATION.cff`:

```bibtex
@software{benaissa2026scftune,
  author       = {Benaissa, Mohammed},
  title        = {{scftune}: Universal multi-objective Bayesian optimisation for DFT SCF charge mixing},
  year         = {2026},
  version      = {0.3.0},
  url          = {https://github.com/medmo13/scftune},
  license      = {MIT}
}
```
