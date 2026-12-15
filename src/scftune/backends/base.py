"""Base data structures and protocol for DFT SCF solver backends."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

RY_TO_EV = 13.605693122994
HA_TO_EV = 27.211386245988


@dataclass
class SCFTrajectory:
    """Normalised SCF convergence trajectory parsed from a DFT solver output."""

    rows: list[dict[str, float]] = field(default_factory=list)
    converged: bool = False
    verified: bool = True
    reasons: list[str] = field(default_factory=list)
    final_energy: float | None = None


class DFTBackend(Protocol):
    """Protocol implemented by every supported DFT code backend."""

    name: str
    default_cmd: str

    def detect(self, work_dir: Path) -> bool:
        """Return True if ``work_dir`` contains input files for this DFT code."""
        ...

    def is_available(self) -> bool:
        """Return True if the corresponding solver executable/package is available locally."""
        ...

    def default_params(self) -> dict[str, Any]:
        """Return the code's standard default SCF mixing parameters for Trial-0 benchmarking."""
        ...

    def find_base_input(self, work_dir: Path) -> Path:
        """Locate the template input file inside ``work_dir``."""
        ...

    def build_search_space(self) -> dict[str, Any]:
        """Return the Hyperopt search space dictionary for this DFT code."""
        ...

    def normalize_params(self, raw: dict[str, Any]) -> dict[str, Any]:
        """Cast raw Hyperopt parameters to canonical solver-ready Python types."""
        ...

    def prepare_trial(
        self,
        work_dir: Path,
        base_input: str,
        params: dict[str, Any],
        max_steps: int,
        **kwargs: Any,
    ) -> Path:
        """Write trial input files for one candidate hyperparameter vector."""
        ...

    def render_best(
        self,
        base_input: str,
        params: dict[str, Any],
        max_steps: int,
        **kwargs: Any,
    ) -> str:
        """Render the optimal configuration text for saving as ``*.best``."""
        ...

    def parse_output(
        self,
        work_dir: Path,
        params: dict[str, Any],
        **kwargs: Any,
    ) -> SCFTrajectory:
        """Parse and verify SCF trajectory and convergence flags from ``work_dir``."""
        ...
