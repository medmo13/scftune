"""Universal trajectory-aware Bayesian optimisation for DFT SCF charge mixing."""

from scftune.backends import (
    BACKENDS,
    ABINITBackend,
    CP2KBackend,
    GPAWBackend,
    ORCABackend,
    PySCFBackend,
    QEBackend,
    SCFTrajectory,
    SIESTABackend,
    VASPBackend,
    detect_backend,
    get_backend,
)
from scftune.objectives import clamp_log10_abs, compute_loss, compute_trajectory_metrics
from scftune.optimizer import build_search_space, normalize_params, optimize_mixing
from scftune.vasp_io import parse_oszicar, render_incar, verify_outcar

__version__ = "0.2.1"

__all__ = [
    "ABINITBackend",
    "BACKENDS",
    "CP2KBackend",
    "GPAWBackend",
    "ORCABackend",
    "PySCFBackend",
    "QEBackend",
    "SCFTrajectory",
    "SIESTABackend",
    "VASPBackend",
    "__version__",
    "build_search_space",
    "clamp_log10_abs",
    "compute_loss",
    "compute_trajectory_metrics",
    "detect_backend",
    "get_backend",
    "normalize_params",
    "optimize_mixing",
    "parse_oszicar",
    "render_incar",
    "verify_outcar",
]
