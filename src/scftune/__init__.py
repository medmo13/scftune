"""Trajectory-aware Bayesian optimisation (Smooth-Log TPE) for VASP meta-GGA charge mixing."""

from scftune.objectives import clamp_log10_abs, compute_loss, compute_trajectory_metrics
from scftune.optimizer import build_search_space, normalize_params, optimize_mixing
from scftune.vasp_io import parse_oszicar, render_incar, verify_outcar

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "build_search_space",
    "clamp_log10_abs",
    "compute_loss",
    "compute_trajectory_metrics",
    "normalize_params",
    "optimize_mixing",
    "parse_oszicar",
    "render_incar",
    "verify_outcar",
]
