# Changelog

All notable changes to `scftune` will be documented in this file.

## [0.1.0] - 2026-12-15

### Added
- Standalone `src/`-layout Python package with `scftune` CLI (`run`, `analyze`, `verify`).
- Exact VASP `OSZICAR` parser (`parse_oszicar`), `OUTCAR` verification (`verify_outcar`), and conditional 9-parameter `INCAR` renderer (`render_incar`).
- Trajectory-aware Smooth-Log objective (`compute_trajectory_metrics`, `compute_loss`) penalising upward jumps in both `log10|dE|` and `log10(rms_c)`, log-linear residual deviation, and continuous non-convergence tail error alongside `sci_only` baseline mode.
- Portable Hyperopt TPE optimiser (`build_search_space`, `normalize_params`, `optimize_mixing`) supporting custom runner callbacks and standard MPI/serial VASP commands.
- Curated benchmark CSVs (`bo_best_params.csv`, `ab_summary.csv`, `screen_results.csv`) under `benchmarks/`.
- GitHub Actions CI (`ruff` + `pytest` on Python 3.10–3.12) and PyPI Trusted Publishing release workflow.
