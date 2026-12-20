"""Registry and auto-detection for DFT solver backends."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from scftune.backends.abinit import ABINITBackend
from scftune.backends.base import DFTBackend, SCFTrajectory
from scftune.backends.cp2k import CP2KBackend
from scftune.backends.gpaw_backend import GPAWBackend
from scftune.backends.orca import ORCABackend
from scftune.backends.pyscf_backend import PySCFBackend
from scftune.backends.qe import QEBackend
from scftune.backends.siesta import SIESTABackend
from scftune.backends.vasp import VASPBackend

BACKENDS: dict[str, type[Any]] = {
    "vasp": VASPBackend,
    "qe": QEBackend,
    "abinit": ABINITBackend,
    "cp2k": CP2KBackend,
    "pyscf": PySCFBackend,
    "siesta": SIESTABackend,
    "gpaw": GPAWBackend,
    "orca": ORCABackend,
}


def detect_backend(work_dir: str | Path) -> Any:
    """Auto-detect which DFT code input files reside inside ``work_dir``."""
    path = Path(work_dir).resolve()
    for backend_cls in BACKENDS.values():
        instance = backend_cls()
        if instance.detect(path):
            return instance
    supported = ", ".join(BACKENDS)
    raise FileNotFoundError(
        f"Could not detect input files for any backend ({supported}) inside {path}."
    )


def get_backend(name: str = "auto", work_dir: str | Path | None = None) -> Any:
    """Return an instantiated backend by name or auto-detect from ``work_dir``."""
    key = name.lower().strip()
    if key == "auto":
        if work_dir is None:
            raise ValueError("work_dir is required when backend='auto'")
        return detect_backend(work_dir)
    if key not in BACKENDS:
        raise ValueError(f"Unknown backend {name!r}; expected one of: auto, {', '.join(BACKENDS)}")
    return BACKENDS[key]()


__all__ = [
    "ABINITBackend",
    "BACKENDS",
    "CP2KBackend",
    "DFTBackend",
    "GPAWBackend",
    "ORCABackend",
    "PySCFBackend",
    "QEBackend",
    "SCFTrajectory",
    "SIESTABackend",
    "VASPBackend",
    "detect_backend",
    "get_backend",
]
