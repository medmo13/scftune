"""ORCA (quantum chemistry GTO / hybrid & meta-GGA DFT) backend adapter."""

from __future__ import annotations

import math
import re
import shutil
from pathlib import Path
from typing import Any

from hyperopt import hp

from scftune.backends.base import HA_TO_EV, SCFTrajectory

_ORCA_ITER_RE = re.compile(
    r"^\s*(\d+)\s+([-\d.Ee+]+)\s+([-\d.Ee+]+)\s+([-\d.Ee+]+)"
)
_SCF_BLOCK_RE = re.compile(r"(%scf\b.*?\bend\b)", re.IGNORECASE | re.DOTALL)


def render_orca_input(base_input: str, params: dict[str, Any], max_steps: int) -> str:
    """Inject tuned ``%scf`` mixing settings cleanly into an ORCA ``.inp`` file."""
    scf_block = "\n".join(
        [
            "%scf",
            f"  MaxIter {int(max_steps)}",
            f"  DIISMaxEq {int(params['diis_maxeq'])}",
            f"  DampFac {float(params['damp_fac']):.3f}",
            f"  DampErr {float(params['damp_err']):.4f}",
            f"  LevelShift {float(params['level_shift']):.3f}",
            f"  ShiftErr {float(params['shift_err']):.4f}",
            f"  DIISStart {float(params['diis_start']):.4f}",
            "end",
        ]
    )
    if _SCF_BLOCK_RE.search(base_input):
        return _SCF_BLOCK_RE.sub(scf_block, base_input, count=1) + "\n"
    return base_input.rstrip() + "\n\n" + scf_block + "\n"


def parse_orca_output(text: str) -> SCFTrajectory:
    """Parse SCF iterations and energy/density errors from an ORCA stdout log."""
    rows: list[dict[str, float]] = []
    in_scf = False
    for line in text.splitlines():
        if "SCF ITERATIONS" in line:
            in_scf = True
            continue
        if in_scf and ("****" in line and rows):
            in_scf = False
            continue
        if not in_scf:
            continue
        m = _ORCA_ITER_RE.match(line)
        if not m:
            continue
        step = int(m.group(1))
        e_ev = float(m.group(2)) * HA_TO_EV
        de_ev = float(m.group(3)) * HA_TO_EV
        rmsc = float(m.group(4)) if m.group(4) else math.nan
        rows.append({"step": float(step), "E": e_ev, "dE": de_ev, "rms_c": rmsc})

    converged = "SCF CONVERGED AFTER" in text
    reasons: list[str] = []
    if not rows:
        reasons.append("no_orca_scf_steps")
    final_e = rows[-1]["E"] if rows else None
    return SCFTrajectory(
        rows=rows,
        converged=converged,
        verified=len(reasons) == 0,
        reasons=reasons,
        final_energy=final_e,
    )


class ORCABackend:
    """Backend for ORCA (GTO DFT including GGA, meta-GGA, and hybrids)."""

    name = "orca"
    default_cmd = "orca scf.inp"
    best_filename = "scf.inp.best"

    def detect(self, work_dir: Path) -> bool:
        for cand in work_dir.glob("*.inp"):
            txt = cand.read_text(errors="replace")
            if "%scf" in txt.lower() or re.search(r"^\s*!\s*\S+", txt, re.MULTILINE):
                return True
        return False

    def is_available(self) -> bool:
        return shutil.which("orca") is not None

    def default_params(self) -> dict[str, Any]:
        return {
            "diis_maxeq": 5,
            "damp_fac": 0.7,
            "damp_err": 0.1,
            "level_shift": 0.0,
            "shift_err": 0.001,
            "diis_start": 0.2,
        }

    def find_base_input(self, work_dir: Path) -> Path:
        for cand in ("scf.inp.template", "scf.inp"):
            p = work_dir / cand
            if p.exists():
                return p
        inps = sorted(work_dir.glob("*.inp"))
        if inps:
            return inps[0]
        raise FileNotFoundError(f"Expected *.inp template in {work_dir}")

    def build_search_space(self) -> dict[str, Any]:
        return {
            "diis_maxeq": hp.randint("diis_maxeq", 4, 15),
            "damp_fac": hp.quniform("damp_fac", 0.0, 0.9, 0.05),
            "damp_err": hp.choice("damp_err", [0.01, 0.05, 0.1, 0.2, 0.5]),
            "level_shift": hp.choice("level_shift", [0.0, 0.0, 0.1, 0.25, 0.5, 1.0]),
            "shift_err": hp.choice("shift_err", [0.0005, 0.001, 0.005, 0.01]),
            "diis_start": hp.choice("diis_start", [0.05, 0.1, 0.2, 0.5]),
        }

    def normalize_params(self, raw: dict[str, Any]) -> dict[str, Any]:
        return {
            "diis_maxeq": int(raw["diis_maxeq"]),
            "damp_fac": round(float(raw["damp_fac"]), 3),
            "damp_err": round(float(raw["damp_err"]), 4),
            "level_shift": round(float(raw["level_shift"]), 3),
            "shift_err": round(float(raw["shift_err"]), 4),
            "diis_start": round(float(raw["diis_start"]), 4),
        }

    def render_best(
        self, base_input: str, params: dict[str, Any], max_steps: int, **kwargs: Any
    ) -> str:
        return render_orca_input(base_input, params=params, max_steps=max_steps)

    def prepare_trial(
        self,
        work_dir: Path,
        base_input: str,
        params: dict[str, Any],
        max_steps: int,
        **kwargs: Any,
    ) -> Path:
        target = work_dir / "scf.inp"
        target.write_text(
            self.render_best(base_input, params=params, max_steps=max_steps), encoding="utf-8"
        )
        return target

    def parse_output(self, work_dir: Path, params: dict[str, Any], **kwargs: Any) -> SCFTrajectory:
        for cand in ("scf.out", "orca.out", "vasp.stdout"):
            p = work_dir / cand
            if p.exists():
                return parse_orca_output(p.read_text(errors="replace"))
        return SCFTrajectory(
            rows=[], converged=False, verified=False, reasons=["missing_orca_output"]
        )
