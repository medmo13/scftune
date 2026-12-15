# Changelog

All notable changes to `scftune` will be documented in this file.

## [0.3.0] - 2026-12-15

### Added
- **All 5 objective modes:** `smooth_log`, `sci_only`, `zero_osc` (`w_up=10.0, w_rmsc=6.0`), `wall_time`, and `hybrid` (wall time + smoothness penalties), plus CLI overrides `--w-up`, `--w-rmsc`, `--w-rmse`.
- **Automatic Trial-0 Baseline:** Runs each backend's standard default mixing parameters as Trial 0 before BO, reporting `baseline`, `sci_reduction_pct`, and `delta_energy_ev` cleanly (skip via `--no-baseline`).
- **Strict Ground-State Energy-Consistency Guard:** Flags and penalises (`250 + ...`) any trial converging to a higher-energy broken-symmetry/excited SCF state (`E > E_min + energy_tol_ev`) both online and during final winner selection.
- **Improved PySCF backend:** Added `init_guess` (`minao`, `atom`, `huckel`, `1e`), `diis_damp`, and zero-inflated `damp`/`level_shift` search distributions.

## [0.2.0] - 2026-12-15

### Added
- Universal pluggable DFT backend architecture (`src/scftune/backends/`) with `--backend auto` auto-detection.
- New solvers: **Quantum ESPRESSO** (`pw.x`), **PySCF** (`RKS`/`UKS` in-process callback), **ABINIT**, and **CP2K**, alongside **VASP**.
- `scftune backends` CLI subcommand and backend-aware `scftune run --backend ...` / `scftune analyze --backend ...`.
- Verified live Smooth-Log BO demonstrations on real local Quantum ESPRESSO (`pw.x`) and PySCF (`r2SCAN`) runs.

## [0.1.0] - 2026-12-15

### Added
- Standalone `src/`-layout Python package with `scftune` CLI (`run`, `analyze`, `verify`).
- Exact VASP `OSZICAR` parser (`parse_oszicar`), `OUTCAR` verification (`verify_outcar`), and conditional 9-parameter `INCAR` renderer (`render_incar`).
- Trajectory-aware Smooth-Log objective (`compute_trajectory_metrics`, `compute_loss`) penalising upward jumps in both `log10|dE|` and `log10(rms_c)`, log-linear residual deviation, and continuous non-convergence tail error alongside `sci_only` baseline mode.
- Portable Hyperopt TPE optimiser (`build_search_space`, `normalize_params`, `optimize_mixing`) supporting custom runner callbacks and standard MPI/serial VASP commands.
- Curated benchmark CSVs (`bo_best_params.csv`, `ab_summary.csv`, `screen_results.csv`) under `benchmarks/`.
- GitHub Actions CI (`ruff` + `pytest` on Python 3.10–3.12) and PyPI Trusted Publishing release workflow.
