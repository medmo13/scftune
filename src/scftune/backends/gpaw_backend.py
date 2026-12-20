"""GPAW (real-space / plane-wave / LCAO PAW DFT) backend adapter."""

from __future__ import annotations

import importlib.util
import json
import math
import re
from pathlib import Path
from typing import Any

from hyperopt import hp

from scftune.backends.base import SCFTrajectory

_GPAW_ITER_RE = re.compile(r"^\s*iter:\s*(\d+)\s+\S+\s+([-\d.Ee+]+)(?:\s+([-\d.Ee+]+))?")


def parse_gpaw_output(text: str) -> SCFTrajectory:
    """Parse SCF iterations from a GPAW text log."""
    rows: list[dict[str, float]] = []
    prev_e: float | None = None
    for line in text.splitlines():
        m = _GPAW_ITER_RE.match(line)
        if not m:
            continue
        step = int(m.group(1))
        e_ev = float(m.group(2))
        de_ev = abs(e_ev) if prev_e is None else (e_ev - prev_e)
        prev_e = e_ev
        rmsc = float(m.group(3)) if m.group(3) is not None else math.nan
        rows.append({"step": float(step), "E": e_ev, "dE": de_ev, "rms_c": rmsc})

    converged = "Converged after" in text
    reasons: list[str] = []
    if not rows:
        reasons.append("no_gpaw_scf_steps")
    final_e = rows[-1]["E"] if rows else None
    return SCFTrajectory(
        rows=rows,
        converged=converged,
        verified=len(reasons) == 0,
        reasons=reasons,
        final_energy=final_e,
    )


class GPAWBackend:
    """Backend for GPAW (PAW DFT in finite-difference, PW, or LCAO mode)."""

    name = "gpaw"
    default_cmd = "python3 gpaw_trial.py"
    best_filename = "gpaw.best.json"

    def detect(self, work_dir: Path) -> bool:
        return (work_dir / "gpaw.json").exists() or (work_dir / "gpaw_job.json").exists()

    def is_available(self) -> bool:
        return importlib.util.find_spec("gpaw") is not None

    def default_params(self) -> dict[str, Any]:
        return {
            "mixer": "Mixer",
            "beta": 0.05,
            "nmaxold": 5,
            "weight": 50.0,
            "eigensolver": "dav",
        }

    def find_base_input(self, work_dir: Path) -> Path:
        for cand in ("gpaw.json", "gpaw_job.json"):
            p = work_dir / cand
            if p.exists():
                return p
        raise FileNotFoundError(f"Expected gpaw.json or gpaw_job.json in {work_dir}")

    def build_search_space(self) -> dict[str, Any]:
        return {
            "mixer": hp.choice("mixer", ["Mixer", "MixerSum", "MixerDif"]),
            "beta": hp.quniform("beta", 0.01, 0.30, 0.01),
            "nmaxold": hp.randint("nmaxold", 3, 12),
            "weight": hp.choice("weight", [20.0, 50.0, 100.0, 150.0]),
            "eigensolver": hp.choice("eigensolver", ["dav", "cg", "rmm-diis"]),
        }

    def normalize_params(self, raw: dict[str, Any]) -> dict[str, Any]:
        return {
            "mixer": str(raw["mixer"]),
            "beta": round(float(raw["beta"]), 3),
            "nmaxold": int(raw["nmaxold"]),
            "weight": round(float(raw["weight"]), 1),
            "eigensolver": str(raw["eigensolver"]),
        }

    def render_best(
        self, base_input: str, params: dict[str, Any], max_steps: int, **kwargs: Any
    ) -> str:
        spec = json.loads(base_input)
        spec["params"] = params
        spec["max_steps"] = int(max_steps)
        return json.dumps(spec, indent=2) + "\n"

    def prepare_trial(
        self,
        work_dir: Path,
        base_input: str,
        params: dict[str, Any],
        max_steps: int,
        **kwargs: Any,
    ) -> Path:
        target = work_dir / "gpaw_trial.json"
        target.write_text(
            self.render_best(base_input, params=params, max_steps=max_steps), encoding="utf-8"
        )
        return target

    def parse_output(self, work_dir: Path, params: dict[str, Any], **kwargs: Any) -> SCFTrajectory:
        for cand in ("gpaw.out", "scf.out", "vasp.stdout"):
            p = work_dir / cand
            if p.exists():
                return parse_gpaw_output(p.read_text(errors="replace"))
        return SCFTrajectory(
            rows=[], converged=False, verified=False, reasons=["missing_gpaw_output"]
        )
