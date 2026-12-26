"""SIESTA (numerical atomic orbitals DFT) backend adapter."""

from __future__ import annotations

import math
import re
import shutil
from pathlib import Path
from typing import Any

from hyperopt import hp

from scftune.backends.base import SCFTrajectory

_SCF_ROW_RE = re.compile(
    r"^\s*(?:scf:|iscf)\s+(\d+)\s+([-\d.Ee+]+)\s+([-\d.Ee+]+)"
    r"(?:\s+[-\d.Ee+]+(?:\s+([-\d.Ee+]+))?)?",
    re.IGNORECASE,
)
_SIESTA_KEYS = (
    "maxscfiterations",
    "dm.mixingweight",
    "dm.numberpulay",
    "dm.numberbroyden",
    "dm.numberkick",
    "dm.kickmixingweight",
)


def render_siesta_input(base_input: str, params: dict[str, Any], max_steps: int) -> str:
    """Return SIESTA ``.fdf`` input with tuned SCF mixing parameters."""
    kept: list[str] = []
    for line in base_input.splitlines():
        token = line.split("#", 1)[0].strip().split(maxsplit=1)
        if token and token[0].lower() in _SIESTA_KEYS:
            continue
        kept.append(line)
    kept.extend(
        [
            f"MaxSCFIterations     {int(max_steps)}",
            f"DM.MixingWeight      {float(params['mixing_weight']):.4f}",
            f"DM.NumberPulay       {int(params['number_pulay'])}",
            f"DM.NumberBroyden     {int(params['number_broyden'])}",
            f"DM.NumberKick        {int(params['number_kick'])}",
            f"DM.KickMixingWeight  {float(params['kick_mixing_weight']):.4f}",
        ]
    )
    return "\n".join(kept) + "\n"


def parse_siesta_output(text: str) -> SCFTrajectory:
    """Parse SCF step energies and density-matrix residuals from SIESTA stdout."""
    rows: list[dict[str, float]] = []
    prev_e: float | None = None
    for line in text.splitlines():
        m = _SCF_ROW_RE.match(line)
        if not m:
            continue
        step = int(m.group(1))
        e_ev = float(m.group(3))  # E_KS(eV); group(2) is Eharris(eV)
        de_ev = abs(e_ev) if prev_e is None else (e_ev - prev_e)
        prev_e = e_ev
        # Column 5 is dDmax; column 4 is FreeEng(eV) and must not be read as rms_c.
        rmsc = float(m.group(4)) if m.group(4) is not None else math.nan
        rows.append({"step": float(step), "E": e_ev, "dE": de_ev, "rms_c": rmsc})

    converged = "SCF Convergence by" in text or "SCF converged" in text
    reasons: list[str] = []
    if not rows:
        reasons.append("no_siesta_scf_steps")
    final_e = rows[-1]["E"] if rows else None
    return SCFTrajectory(
        rows=rows,
        converged=converged,
        verified=len(reasons) == 0,
        reasons=reasons,
        final_energy=final_e,
    )


class SIESTABackend:
    """Backend for SIESTA (LCAO / numerical atomic orbital DFT)."""

    name = "siesta"
    default_cmd = "siesta scf.fdf"
    best_filename = "scf.fdf.best"

    def detect(self, work_dir: Path) -> bool:
        return (work_dir / "scf.fdf").exists() or any(work_dir.glob("*.fdf"))

    def is_available(self) -> bool:
        return shutil.which("siesta") is not None

    def default_params(self) -> dict[str, Any]:
        return {
            "mixing_weight": 0.25,
            "number_pulay": 0,
            "number_broyden": 0,
            "number_kick": 0,
            "kick_mixing_weight": 0.5,
        }

    def find_base_input(self, work_dir: Path) -> Path:
        for cand in ("scf.fdf.template", "scf.fdf"):
            p = work_dir / cand
            if p.exists():
                return p
        fdfs = sorted(work_dir.glob("*.fdf"))
        if fdfs:
            return fdfs[0]
        raise FileNotFoundError(f"Expected *.fdf template in {work_dir}")

    def build_search_space(self) -> dict[str, Any]:
        return {
            "mixing_weight": hp.quniform("mixing_weight", 0.02, 0.60, 0.01),
            "number_pulay": hp.randint("number_pulay", 0, 10),
            "number_broyden": hp.randint("number_broyden", 0, 6),
            "number_kick": hp.choice("number_kick", [0, 0, 20, 40]),
            "kick_mixing_weight": hp.quniform("kick_mixing_weight", 0.1, 0.8, 0.05),
        }

    def normalize_params(self, raw: dict[str, Any]) -> dict[str, Any]:
        return {
            "mixing_weight": round(float(raw["mixing_weight"]), 4),
            "number_pulay": int(raw["number_pulay"]),
            "number_broyden": int(raw["number_broyden"]),
            "number_kick": int(raw["number_kick"]),
            "kick_mixing_weight": round(float(raw["kick_mixing_weight"]), 4),
        }

    def render_best(
        self, base_input: str, params: dict[str, Any], max_steps: int, **kwargs: Any
    ) -> str:
        return render_siesta_input(base_input, params=params, max_steps=max_steps)

    def prepare_trial(
        self,
        work_dir: Path,
        base_input: str,
        params: dict[str, Any],
        max_steps: int,
        **kwargs: Any,
    ) -> Path:
        target = work_dir / "scf.fdf"
        target.write_text(
            self.render_best(base_input, params=params, max_steps=max_steps), encoding="utf-8"
        )
        return target

    def parse_output(self, work_dir: Path, params: dict[str, Any], **kwargs: Any) -> SCFTrajectory:
        for cand in ("scf.out", "vasp.stdout"):
            p = work_dir / cand
            if p.exists():
                return parse_siesta_output(p.read_text(errors="replace"))
        return SCFTrajectory(
            rows=[], converged=False, verified=False, reasons=["missing_siesta_output"]
        )
