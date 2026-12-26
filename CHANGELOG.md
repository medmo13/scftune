# Changelog

All notable changes to `scftune` will be documented in this file.

## [0.2.1] - 2026-12-25

### Added
- Explicit `n_startup_jobs: int = 20` parameter in `optimize_mixing` (and `--n-startup-jobs` CLI flag) with a `UserWarning` when `sampler="tpe"` and `max_evals <= n_startup_jobs`.
- Explicit `ediff: float = 1.0e-6` parameter in `compute_loss` and `optimize_mixing` (plus `--ediff` CLI flag for `run`/`analyze`), replacing hardcoded `-6.0` with `math.log10(ediff)` and validating `ediff > 0` (finite) and `sci_dav >= 0`.
- Re-exported `GPAWBackend`, `ORCABackend`, and `SIESTABackend` from top-level `scftune.__all__`.
- Documented exact trajectory indexing conventions (`p_up_de` over 1-based steps `k >= 3`, `p_up_rmsc`, `rmse_lin`, `tail_log_de`) in `compute_trajectory_metrics`.
- Expanded regression tests for `ediff`, `n_startup_jobs` warning, retroactive `wrong_state` ground-state guard, NaN/Inf energy handling, and backend parser/CLI fixes.

### Fixed
- `optimizer.py`: prevented NaN/Inf `final_energy` values from poisoning `e_min_verified` / `e_min_global` or beating trials with finite verified energies during winner selection; validated `max_evals >= 1`, `n_startup_jobs >= 0`, and finite positive `ediff`.
- `cli.py`: fixed `scftune analyze` for `siesta`, `gpaw`, `orca`, and `pyscf` to parse the passed `log_file` directly instead of looking for hardcoded filenames in `log_file.parent`.
- `abinit.py`: fixed false-positive convergence detection where `"not converged"` / `"was not enough scf cycles to converge"` matched substring `"converged"`, and added `scf.out` to `parse_output` fallback names.
- `siesta.py`: changed `default_cmd` from shell redirection `"siesta < scf.fdf > scf.out"` to `"siesta scf.fdf"` (compatible with `subprocess.run` without `shell=True`), and fixed `_SCF_ROW_RE` to parse `E_KS(eV)` (col 3) as `E` and `dDmax` (col 5) as `rms_c` instead of misreading `FreeEng(eV)` (col 4).
- `orca.py`: tightened `%scf ... end` regex with `\bend\b` word boundary and restricted `detect()` to match ORCA `!` keyword lines at line start (`^\s*!\s*\S+`) rather than any `!` anywhere in a `.inp` file.
- `pyscf_backend.py`: guarded non-finite `final_energy` as `None` when serializing `pyscf_trace.json`.

### Notes
- `pyproject.toml` declares `requires-python = ">=3.10"` and CI tests Python 3.10–3.12 (`ruff target-version = "py310"`). Modules retain `from __future__ import annotations` and `typing` imports compatible with Python 3.8 syntax, though Python 3.8/3.9 are not tested in CI.

## [0.2.0] - 2026-12-20

### Added
- Expanded DFT backend registry from 5 to **8 backends** by adding **SIESTA** (`siesta`), **GPAW** (`gpaw`), and **ORCA** (`orca`).
- Added `--preset` (`default`, `hybrid`, `slab`, `magnetic`) weight presets and `--sampler` (`tpe`, `random`) search-algorithm selector to `scftune run`.
- Added Python 3.8 syntax compatibility imports (`from __future__ import annotations`, `typing.Callable`).

## [0.1.2] - 2026-12-15

### Added
- **Five objective modes:** `smooth_log`, `sci_only`, `zero_osc` (`w_up=10.0, w_rmsc=6.0`), `wall_time`, and `hybrid` (wall time + smoothness penalties), plus CLI overrides `--w-up`, `--w-rmsc`, `--w-rmse`.
- **Automatic Trial-0 Baseline:** Runs each backend's standard default mixing parameters as Trial 0 before BO, reporting `baseline`, `sci_reduction_pct`, and `delta_energy_ev` cleanly (skip via `--no-baseline`).
- **Strict Ground-State Energy-Consistency Guard:** Flags and penalises (`250 + ...`) any trial converging to a higher-energy broken-symmetry/excited SCF state (`E > E_min + energy_tol_ev`) both online and during final winner selection.
- **Refined PySCF backend:** Added `init_guess` (`minao`, `atom`, `huckel`, `1e`), `diis_damp`, and zero-inflated `damp`/`level_shift` search distributions.

## [0.1.1] - 2026-12-15

### Added
- Universal pluggable DFT backend architecture (`src/scftune/backends/`) with `--backend auto` auto-detection.
- Multi-code solver support: **Quantum ESPRESSO** (`pw.x`), **PySCF** (`RKS`/`UKS`), **ABINIT**, and **CP2K**, alongside **VASP**.
- `scftune backends` CLI subcommand and backend-aware `scftune run --backend ...` / `scftune analyze --backend ...`.
- Verified live Smooth-Log BO demonstrations on local Quantum ESPRESSO (`pw.x`) and PySCF (`r2SCAN`) runs.

## [0.1.0] - 2026-12-15

### Added
- Standalone `src/`-layout Python package with `scftune` CLI (`run`, `analyze`, `verify`).
- Exact VASP `OSZICAR` parser (`parse_oszicar`), `OUTCAR` verification (`verify_outcar`), and conditional 9-parameter `INCAR` renderer (`render_incar`).
- Trajectory-aware Smooth-Log objective (`compute_trajectory_metrics`, `compute_loss`) and `sci_only` mode.
- Curated benchmark CSVs (`bo_best_params.csv`, `ab_summary.csv`, `screen_results.csv`) under `benchmarks/`.
- GitHub Actions CI (`ruff` + `pytest` on Python 3.10–3.12) and PyPI Trusted Publishing release workflow.
