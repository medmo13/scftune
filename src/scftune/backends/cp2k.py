"""CP2K backend adapter."""

from __future__ import annotations

import math
import re
import shutil
from pathlib import Path
from typing import Any

from hyperopt import hp

from scftune.backends.base import HA_TO_EV, SCFTrajectory

_CP2K_STEP_RE = re.compile(
    r"^\s*(\d+)\s+\S+\s+\S+\s+[\d.Ee+-]+\s+([-\d.Ee+]+)\s+([-\d.Ee+]+)\s+([-\d.Ee+]+)"
)
_MIXING_SECTION_RE = re.compile(
    r"&MIXING\b.*?&END MIXING", re.IGNORECASE | re.DOTALL
)
_MAX_SCF_RE = re.compile(r"(^\s*MAX_SCF\s+)\d+", re.IGNORECASE | re.MULTILINE)


def render_cp2k_input(base_input: str, params: dict[str, Any], max_steps: int) -> str:
    """Update ``&MIXING`` and ``MAX_SCF`` inside a CP2K input file."""
    text = _MAX_SCF_RE.sub(rf"\g<1>{int(max_steps)}", base_input)
    mixing_block = "\n".join(
        [
            "    &MIXING",
            f"      METHOD {params['method']}",
            f"      ALPHA {float(params['alpha']):.3f}",
            f"      BETA {float(params['beta']):.3f}",
            f"      NBUFFER {int(params['nbuffer'])}",
            f"      NSKIP {int(params['nskip'])}",
            "    &END MIXING",
        ]
    )
    if _MIXING_SECTION_RE.search(text):
        return _MIXING_SECTION_RE.sub(mixing_block.strip(), text, count=1)

    end_scf = re.search(r"&END SCF", text, re.IGNORECASE)
    if end_scf:
        return text[: end_scf.start()] + mixing_block + "\n  " + text[end_scf.start() :]
    return text.rstrip() + "\n" + mixing_block + "\n"


def parse_cp2k_output(text: str) -> SCFTrajectory:
    """Parse SCF step rows and convergence flag from CP2K stdout."""
    rows: list[dict[str, float]] = []
    for line in text.splitlines():
        m = _CP2K_STEP_RE.match(line)
        if not m:
            continue
        rows.append(
            {
                "step": float(int(m.group(1))),
                "rms_c": float(m.group(2)),
                "E": float(m.group(3)) * HA_TO_EV,
                "dE": float(m.group(4)) * HA_TO_EV,
            }
        )

    converged = "SCF run converged in" in text
    clean = converged or "SCF run NOT converged" in text or "PROGRAM ENDED" in text
    reasons: list[str] = []
    if not rows:
        reasons.append("no_cp2k_scf_rows")
    if not clean:
        reasons.append("incomplete_cp2k_output")

    final_e = rows[-1]["E"] if rows and not math.isnan(rows[-1]["E"]) else None
    return SCFTrajectory(
        rows=rows,
        converged=converged,
        verified=len(reasons) == 0,
        reasons=reasons,
        final_energy=final_e,
    )


class CP2KBackend:
    """Backend for CP2K Gaussian and Plane Waves (GPW/GAPW) DFT."""

    name = "cp2k"
    default_cmd = "cp2k.ssmp -i scf.inp"
    best_filename = "scf.inp.best"

    def detect(self, work_dir: Path) -> bool:
        if (work_dir / "scf.inp").exists() or (work_dir / "scf.inp.template").exists():
            return True
        for path in work_dir.glob("*.inp"):
            if "&force_eval" in path.read_text(errors="replace").lower():
                return True
        return False

    def is_available(self) -> bool:
        return shutil.which("cp2k.ssmp") is not None or shutil.which("cp2k.popt") is not None

    def default_params(self) -> dict[str, Any]:
        return {
            "method": "BROYDEN_MIXING",
            "alpha": 0.4,
            "beta": 1.5,
            "nbuffer": 8,
            "nskip": 0,
        }

    def find_base_input(self, work_dir: Path) -> Path:
        for candidate in ("scf.inp.template", "scf.inp"):
            path = work_dir / candidate
            if path.exists():
                return path
        inp_files = sorted(work_dir.glob("*.inp"))
        if inp_files:
            return inp_files[0]
        raise FileNotFoundError(f"Expected scf.inp template in {work_dir}")

    def build_search_space(self) -> dict[str, Any]:
        return {
            "method": hp.choice(
                "method",
                ["BROYDEN_MIXING", "PULAY_MIXING", "KERKER_MIXING", "DIRECT_P_MIXING"],
            ),
            "alpha": hp.quniform("alpha", 0.05, 0.80, 0.01),
            "beta": hp.quniform("beta", 0.10, 2.00, 0.01),
            "nbuffer": hp.randint("nbuffer", 4, 15),
            "nskip": hp.randint("nskip", 0, 4),
        }

    def normalize_params(self, raw: dict[str, Any]) -> dict[str, Any]:
        return {
            "method": str(raw["method"]),
            "alpha": round(float(raw["alpha"]), 3),
            "beta": round(float(raw["beta"]), 3),
            "nbuffer": int(raw["nbuffer"]),
            "nskip": int(raw["nskip"]),
        }

    def render_best(
        self,
        base_input: str,
        params: dict[str, Any],
        max_steps: int,
        **kwargs: Any,
    ) -> str:
        return render_cp2k_input(base_input, params=params, max_steps=max_steps)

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
        for candidate in ("scf.out", "vasp.stdout"):
            path = work_dir / candidate
            if path.exists():
                return parse_cp2k_output(path.read_text(errors="replace"))
        return SCFTrajectory(rows=[], converged=False, verified=False, reasons=["missing_cp2k_out"])
