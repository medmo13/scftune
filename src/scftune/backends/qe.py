"""Quantum ESPRESSO (pw.x) backend adapter."""

from __future__ import annotations

import math
import re
import shutil
from pathlib import Path
from typing import Any

from hyperopt import hp

from scftune.backends.base import RY_TO_EV, SCFTrajectory

_ITER_RE = re.compile(r"^\s*iteration\s+#\s*(\d+)")
_ENERGY_RE = re.compile(r"total energy\s*=\s*([-\d.Ee+]+)\s*Ry")
_ACC_RE = re.compile(r"estimated scf accuracy\s*<\s*([-\d.Ee+]+)\s*Ry")
_ELEC_BLOCK_RE = re.compile(r"(&ELECTRONS\b.*?)(^[\s]*/)", re.IGNORECASE | re.DOTALL | re.MULTILINE)

_QE_MIXING_KEYS = (
    "electron_maxstep",
    "mixing_mode",
    "mixing_beta",
    "mixing_ndim",
    "diagonalization",
)


def render_qe_input(base_input: str, params: dict[str, Any], max_steps: int) -> str:
    """Inject tuned mixing settings cleanly into the ``&ELECTRONS`` namelist."""
    match = _ELEC_BLOCK_RE.search(base_input)
    block_lines = [
        f"  electron_maxstep = {int(max_steps)}",
        f"  mixing_mode      = '{params['mixing_mode']}'",
        f"  mixing_beta      = {float(params['mixing_beta']):.3f}",
        f"  mixing_ndim      = {int(params['mixing_ndim'])}",
        f"  diagonalization  = '{params['diagonalization']}'",
    ]

    if not match:
        suffix = "\n".join(["&ELECTRONS", *block_lines, "/"]) + "\n"
        return base_input.rstrip() + "\n" + suffix

    body = match.group(1)
    end_slash = match.group(2)
    filtered: list[str] = []
    for line in body.splitlines():
        key_part = line.split("=", maxsplit=1)[0].strip().lower()
        if any(key_part == k or key_part.startswith(f"{k}(") for k in _QE_MIXING_KEYS):
            continue
        filtered.append(line)

    new_elec = "\n".join([*filtered, *block_lines]) + "\n" + end_slash
    return base_input[: match.start()] + new_elec + base_input[match.end() :]


def parse_qe_output(text: str) -> SCFTrajectory:
    """Parse iteration energies and SCF accuracy from ``pw.x`` stdout."""
    rows: list[dict[str, float]] = []
    cur_step: int | None = None
    cur_energy_ev: float | None = None
    cur_acc_ev: float = math.nan
    prev_energy_ev: float | None = None

    def _flush() -> None:
        nonlocal prev_energy_ev
        if cur_step is None:
            return
        if cur_energy_ev is not None:
            de_ev = (
                abs(cur_energy_ev) if prev_energy_ev is None else (cur_energy_ev - prev_energy_ev)
            )
            e_ev = cur_energy_ev
            prev_energy_ev = cur_energy_ev
        else:
            de_ev = cur_acc_ev if not math.isnan(cur_acc_ev) else math.nan
            e_ev = math.nan
        rows.append(
            {
                "step": float(cur_step),
                "E": e_ev,
                "dE": de_ev,
                "rms_c": cur_acc_ev,
            }
        )

    for line in text.splitlines():
        m_it = _ITER_RE.match(line)
        if m_it:
            _flush()
            cur_step = int(m_it.group(1))
            cur_energy_ev = None
            cur_acc_ev = math.nan
            continue
        m_en = _ENERGY_RE.search(line)
        if m_en and cur_step is not None:
            cur_energy_ev = float(m_en.group(1)) * RY_TO_EV
            continue
        m_acc = _ACC_RE.search(line)
        if m_acc and cur_step is not None:
            cur_acc_ev = float(m_acc.group(1)) * RY_TO_EV
    _flush()

    converged = "convergence has been achieved" in text
    job_done = "JOB DONE." in text
    reasons: list[str] = []
    if not rows:
        reasons.append("no_iterations_found")
    if not converged and "convergence NOT achieved" not in text and not job_done:
        reasons.append("incomplete_pw_output")

    final_e = rows[-1]["E"] if rows and not math.isnan(rows[-1]["E"]) else None
    return SCFTrajectory(
        rows=rows,
        converged=converged,
        verified=len(reasons) == 0,
        reasons=reasons,
        final_energy=final_e,
    )


class QEBackend:
    """Backend for Quantum ESPRESSO (``pw.x``)."""

    name = "qe"
    default_cmd = "pw.x -in scf.in"
    best_filename = "scf.in.best"

    def detect(self, work_dir: Path) -> bool:
        if (work_dir / "scf.in").exists() or (work_dir / "scf.in.template").exists():
            return True
        for path in work_dir.glob("*.in"):
            txt = path.read_text(errors="replace")
            if "&electrons" in txt.lower() or "&control" in txt.lower():
                return True
        return False

    def is_available(self) -> bool:
        return shutil.which("pw.x") is not None

    def default_params(self) -> dict[str, Any]:
        return {
            "mixing_mode": "plain",
            "mixing_beta": 0.7,
            "mixing_ndim": 8,
            "diagonalization": "david",
        }

    def find_base_input(self, work_dir: Path) -> Path:
        for candidate in ("scf.in.template", "scf.in"):
            path = work_dir / candidate
            if path.exists():
                return path
        in_files = sorted(work_dir.glob("*.in"))
        if in_files:
            return in_files[0]
        raise FileNotFoundError(f"Expected scf.in or *.in template in {work_dir}")

    def build_search_space(self) -> dict[str, Any]:
        return {
            "mixing_mode": hp.choice("mixing_mode", ["plain", "TF", "local-TF"]),
            "mixing_beta": hp.quniform("mixing_beta", 0.05, 0.90, 0.01),
            "mixing_ndim": hp.randint("mixing_ndim", 4, 15),
            "diagonalization": hp.choice("diagonalization", ["david", "cg"]),
        }

    def normalize_params(self, raw: dict[str, Any]) -> dict[str, Any]:
        return {
            "mixing_mode": str(raw["mixing_mode"]),
            "mixing_beta": round(float(raw["mixing_beta"]), 3),
            "mixing_ndim": int(raw["mixing_ndim"]),
            "diagonalization": str(raw["diagonalization"]),
        }

    def render_best(
        self,
        base_input: str,
        params: dict[str, Any],
        max_steps: int,
        **kwargs: Any,
    ) -> str:
        return render_qe_input(base_input, params=params, max_steps=max_steps)

    def prepare_trial(
        self,
        work_dir: Path,
        base_input: str,
        params: dict[str, Any],
        max_steps: int,
        **kwargs: Any,
    ) -> Path:
        target = work_dir / "scf.in"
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
        for candidate in ("scf.out", "vasp.stdout", "pw.out"):
            path = work_dir / candidate
            if path.exists():
                return parse_qe_output(path.read_text(errors="replace"))
        return SCFTrajectory(
            rows=[], converged=False, verified=False, reasons=["missing_qe_output"]
        )
