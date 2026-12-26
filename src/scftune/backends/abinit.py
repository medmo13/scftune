"""ABINIT backend adapter."""

from __future__ import annotations

import math
import re
import shutil
from pathlib import Path
from typing import Any

from hyperopt import hp

from scftune.backends.base import HA_TO_EV, SCFTrajectory

_ETOT_RE = re.compile(r"^\s*ETOT\s+(\d+)\s+([-\d.Ee+]+)\s+([-\d.Ee+]+)\s+([-\d.Ee+]+)")
_ABINIT_KEYS = ("nstep", "iscf", "diemac", "diemix", "npulayit", "iprcel")


def render_abinit_input(base_input: str, params: dict[str, Any], max_steps: int) -> str:
    """Replace mixing keywords cleanly inside an ABINIT ``.abi`` input file."""
    kept: list[str] = []
    for line in base_input.splitlines():
        head = line.split("#", maxsplit=1)[0].strip().split()
        if head and head[0].lower() in _ABINIT_KEYS:
            continue
        kept.append(line)

    block = [
        f"nstep {int(max_steps)}",
        f"iscf {int(params['iscf'])}",
        f"diemac {float(params['diemac']):.1f}",
        f"diemix {float(params['diemix']):.3f}",
        f"npulayit {int(params['npulayit'])}",
        f"iprcel {int(params['iprcel'])}",
    ]
    return "\n".join([*kept, *block]) + "\n"


def parse_abinit_output(text: str) -> SCFTrajectory:
    """Parse ``ETOT`` step rows and convergence flag from an ABINIT ``.abo``/stdout log."""
    rows: list[dict[str, float]] = []
    for line in text.splitlines():
        m = _ETOT_RE.match(line)
        if not m:
            continue
        rows.append(
            {
                "step": float(int(m.group(1))),
                "E": float(m.group(2)) * HA_TO_EV,
                "dE": float(m.group(3)) * HA_TO_EV,
                "rms_c": float(m.group(4)) * HA_TO_EV,
            }
        )

    low = text.lower()
    not_conv = (
        "was not enough scf cycles to converge" in low
        or "not converged" in low
        or "unconverged" in low
    )
    conv_marker = bool(
        re.search(r"at scf step\s+\d+,\s*\w+\s+(?:is|are)\s+converged", low)
        or "iterations are converged" in low
        or "scf cycle converged" in low
        or ("delivered" in low and not not_conv)
    )
    clean = "calculation completed" in low
    converged = conv_marker and not not_conv and clean
    reasons: list[str] = []
    if not rows:
        reasons.append("no_ETOT_rows")
    if not clean:
        reasons.append("incomplete_abinit_output")

    final_e = rows[-1]["E"] if rows and not math.isnan(rows[-1]["E"]) else None
    return SCFTrajectory(
        rows=rows,
        converged=converged,
        verified=len(reasons) == 0,
        reasons=reasons,
        final_energy=final_e,
    )


class ABINITBackend:
    """Backend for ABINIT plane-wave / PAW DFT."""

    name = "abinit"
    default_cmd = "abinit scf.abi"
    best_filename = "scf.abi.best"

    def detect(self, work_dir: Path) -> bool:
        return (work_dir / "scf.abi").exists() or bool(list(work_dir.glob("*.abi")))

    def is_available(self) -> bool:
        return shutil.which("abinit") is not None

    def default_params(self) -> dict[str, Any]:
        return {
            "iscf": 7,
            "diemac": 1000.0,
            "diemix": 0.7,
            "npulayit": 7,
            "iprcel": 0,
        }

    def find_base_input(self, work_dir: Path) -> Path:
        for candidate in ("scf.abi.template", "scf.abi"):
            path = work_dir / candidate
            if path.exists():
                return path
        abi_files = sorted(work_dir.glob("*.abi"))
        if abi_files:
            return abi_files[0]
        raise FileNotFoundError(f"Expected scf.abi template in {work_dir}")

    def build_search_space(self) -> dict[str, Any]:
        return {
            "iscf": hp.choice("iscf", [2, 3, 5, 7, 17]),
            "diemac": hp.quniform("diemac", 1.0, 1000.0, 1.0),
            "diemix": hp.quniform("diemix", 0.05, 1.0, 0.01),
            "npulayit": hp.randint("npulayit", 4, 15),
            "iprcel": hp.choice("iprcel", [0, 45]),
        }

    def normalize_params(self, raw: dict[str, Any]) -> dict[str, Any]:
        return {
            "iscf": int(raw["iscf"]),
            "diemac": round(float(raw["diemac"]), 1),
            "diemix": round(float(raw["diemix"]), 3),
            "npulayit": int(raw["npulayit"]),
            "iprcel": int(raw["iprcel"]),
        }

    def render_best(
        self,
        base_input: str,
        params: dict[str, Any],
        max_steps: int,
        **kwargs: Any,
    ) -> str:
        return render_abinit_input(base_input, params=params, max_steps=max_steps)

    def prepare_trial(
        self,
        work_dir: Path,
        base_input: str,
        params: dict[str, Any],
        max_steps: int,
        **kwargs: Any,
    ) -> Path:
        target = work_dir / "scf.abi"
        target.write_text(
            self.render_best(base_input, params=params, max_steps=max_steps),
            encoding="utf-8",
        )
        return target

    def parse_output(
        self,
        work_dir: Path,
        params: dict[str, Any],
        **kwargs: Any,
    ) -> SCFTrajectory:
        for candidate in ("scf.abo", "scf.out", "vasp.stdout"):
            path = work_dir / candidate
            if path.exists():
                return parse_abinit_output(path.read_text(errors="replace"))
        return SCFTrajectory(rows=[], converged=False, verified=False, reasons=["missing_abo"])
