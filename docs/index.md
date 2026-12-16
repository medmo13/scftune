<p align="center"><img src="assets/scftune_banner.svg" alt="scftune" width="100%"/></p>

# `scftune`

Universal multi-objective, trajectory-aware Bayesian optimisation (`Hyperopt TPE`) for self-consistent field (SCF) charge mixing across **VASP**, **Quantum ESPRESSO**, **PySCF**, **ABINIT**, and **CP2K**.

## Design Principles

1. **Five selectable objective modes**: `smooth_log`, `zero_osc`, `sci_only`, `wall_time`, and `hybrid`.
2. **Automatic Trial-0 baseline benchmarking**: Evaluates each solver's default mixer to report exact step reductions (`sci_reduction_pct`), wall-time speedup, and total-energy agreement (`delta_energy_ev`).
3. **Ground-state energy-consistency guard**: Penalises converged trials that land in higher-energy broken-symmetry or excited SCF branches (`|E - E_min| > energy_tol_ev`).
