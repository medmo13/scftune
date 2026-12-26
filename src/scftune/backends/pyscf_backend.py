"""PySCF (Python molecular / libxc DFT) backend adapter."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
from typing import Any

from hyperopt import hp

from scftune.backends.base import HA_TO_EV, SCFTrajectory


def run_pyscf_spec(trial_json: Path) -> int:
    """Execute one PySCF DFT SCF job defined by ``trial_json`` and write ``pyscf_trace.json``."""
    from pyscf import dft, gto, scf

    spec = json.loads(trial_json.read_text(encoding="utf-8"))
    params = spec["params"]
    max_steps = int(spec["max_steps"])
    conv_tol = float(spec.get("conv_tol", 1.0e-7))

    mol = gto.M(
        atom=spec["atom"],
        basis=spec.get("basis", "def2-svp"),
        spin=int(spec.get("spin", 0)),
        charge=int(spec.get("charge", 0)),
        verbose=0,
    )
    if bool(spec.get("unrestricted", mol.spin != 0)):
        mf = dft.UKS(mol)
    else:
        mf = dft.RKS(mol)
    mf.xc = spec.get("xc", "r2scan")
    mf.init_guess = str(params.get("init_guess", "minao"))
    mf.conv_tol = conv_tol
    mf.max_cycle = max_steps
    mf.diis_space = int(params["diis_space"])
    mf.diis_start_cycle = int(params["diis_start_cycle"])
    mf.diis_damp = float(params.get("diis_damp", 0.0))
    mf.damp = float(params["damp"])
    mf.level_shift = float(params["level_shift"])

    diis_name = str(params.get("diis_method", "CDIIS")).upper()
    if diis_name == "EDIIS":
        mf.DIIS = scf.EDIIS
    elif diis_name == "ADIIS":
        mf.DIIS = scf.ADIIS
    else:
        mf.DIIS = scf.CDIIS

    rows: list[dict[str, float]] = []
    prev_e_ev: float | None = None

    def _callback(envs: dict[str, Any]) -> None:
        nonlocal prev_e_ev
        cycle = int(envs.get("cycle", len(rows) + 1))
        e_ha = float(envs["e_tot"])
        e_ev = e_ha * HA_TO_EV
        de_ev = abs(e_ev) if prev_e_ev is None else (e_ev - prev_e_ev)
        prev_e_ev = e_ev
        norm_g = envs.get("norm_gorb", math.nan)
        rmsc = float(norm_g) if norm_g is not None else math.nan
        rows.append({"step": float(cycle), "E": e_ev, "dE": de_ev, "rms_c": rmsc})

    mf.callback = _callback
    mf.kernel()

    final_e_ev = float(mf.e_tot) * HA_TO_EV
    trace_path = trial_json.parent / "pyscf_trace.json"
    trace_path.write_text(
        json.dumps(
            {
                "rows": rows,
                "converged": bool(mf.converged),
                "verified": True,
                "reasons": [],
                "final_energy": final_e_ev if math.isfinite(final_e_ev) else None,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return 0


class PySCFBackend:
    """In-process backend for PySCF DFT (supports ``libxc`` meta-GGAs)."""

    name = "pyscf"
    default_cmd = "python3 -c 'import scftune'"
    best_filename = "pyscf.best.json"

    def detect(self, work_dir: Path) -> bool:
        return (work_dir / "pyscf.json").exists() or (work_dir / "pyscf_job.json").exists()

    def is_available(self) -> bool:
        return importlib.util.find_spec("pyscf") is not None

    def default_params(self) -> dict[str, Any]:
        return {
            "init_guess": "minao",
            "diis_method": "CDIIS",
            "diis_space": 8,
            "diis_start_cycle": 1,
            "diis_damp": 0.0,
            "damp": 0.0,
            "level_shift": 0.0,
        }

    def find_base_input(self, work_dir: Path) -> Path:
        for candidate in ("pyscf.json", "pyscf_job.json"):
            path = work_dir / candidate
            if path.exists():
                return path
        raise FileNotFoundError(f"Expected pyscf.json or pyscf_job.json in {work_dir}")

    def build_search_space(self) -> dict[str, Any]:
        return {
            "init_guess": hp.choice("init_guess", ["minao", "atom", "huckel", "1e"]),
            "diis_method": hp.choice("diis_method", ["CDIIS", "ADIIS", "EDIIS"]),
            "diis_space": hp.randint("diis_space", 4, 21),
            "diis_start_cycle": hp.randint("diis_start_cycle", 1, 5),
            "diis_damp": hp.choice("diis_damp", [0.0, 0.0, 0.05, 0.1, 0.2, 0.35, 0.5]),
            "damp": hp.choice("damp", [0.0, 0.0, 0.0, 0.1, 0.2, 0.35, 0.5]),
            "level_shift": hp.choice("level_shift", [0.0, 0.0, 0.0, 0.05, 0.1, 0.2]),
        }

    def normalize_params(self, raw: dict[str, Any]) -> dict[str, Any]:
        return {
            "init_guess": str(raw.get("init_guess", "minao")),
            "diis_method": str(raw["diis_method"]),
            "diis_space": int(raw["diis_space"]),
            "diis_start_cycle": int(raw["diis_start_cycle"]),
            "diis_damp": round(float(raw.get("diis_damp", 0.0)), 3),
            "damp": round(float(raw["damp"]), 3),
            "level_shift": round(float(raw["level_shift"]), 3),
        }

    def render_best(
        self,
        base_input: str,
        params: dict[str, Any],
        max_steps: int,
        **kwargs: Any,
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
        target = work_dir / "pyscf_trial.json"
        target.write_text(
            self.render_best(base_input, params=params, max_steps=max_steps),
            encoding="utf-8",
        )
        return target

    def make_runner(self) -> Any:
        def _run(work_dir: Path) -> int:
            return run_pyscf_spec(work_dir / "pyscf_trial.json")

        return _run

    def parse_output(
        self,
        work_dir: Path,
        params: dict[str, Any],
        **kwargs: Any,
    ) -> SCFTrajectory:
        trace_path = work_dir / "pyscf_trace.json"
        if not trace_path.exists():
            return SCFTrajectory(
                rows=[], converged=False, verified=False, reasons=["missing_pyscf_trace"]
            )
        data = json.loads(trace_path.read_text(encoding="utf-8"))
        return SCFTrajectory(
            rows=list(data.get("rows", [])),
            converged=bool(data.get("converged", False)),
            verified=bool(data.get("verified", True)),
            reasons=list(data.get("reasons", [])),
            final_energy=data.get("final_energy"),
        )
