"""VASP backend adapter wrapping vasp_io and the 9-parameter TPE mixing space."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from hyperopt import hp

from scftune.backends.base import SCFTrajectory
from scftune.vasp_io import parse_oszicar, render_incar, verify_outcar


class VASPBackend:
    """Backend for Vienna Ab initio Simulation Package (VASP)."""

    name = "vasp"
    default_cmd = "vasp_std"
    best_filename = "INCAR.best"

    def detect(self, work_dir: Path) -> bool:
        return (work_dir / "INCAR_in").exists() or (work_dir / "INCAR").exists()

    def is_available(self) -> bool:
        return shutil.which("vasp_std") is not None

    def default_params(self) -> dict[str, Any]:
        return {
            "IMIX": 4,
            "LMIXTAU": False,
            "NELMDL": -5,
            "AMIX": 0.4,
            "BMIX": 1.0,
            "AMIN": 0.1,
            "WC": 100,
            "MIXPRE": 1,
            "MAXMIX": -45,
        }

    def find_base_input(self, work_dir: Path) -> Path:
        for candidate in ("INCAR_in", "INCAR"):
            path = work_dir / candidate
            if path.exists():
                return path
        raise FileNotFoundError(f"Expected template INCAR_in or INCAR in {work_dir}")

    def build_search_space(self) -> dict[str, Any]:
        return {
            "IMIX": hp.choice("IMIX", [1, 2, 4]),
            "LMIXTAU": hp.choice("LMIXTAU", [True, False]),
            "NELMDL": hp.randint("NELMDL", -5, -1),
            "AMIX": hp.quniform("AMIX", 0.001, 2.0, 0.001),
            "BMIX": hp.quniform("BMIX", 0.001, 2.0, 0.001),
            "AMIN": hp.quniform("AMIN", 0.001, 2.0, 0.001),
            "WC": hp.randint("WC", 0, 1000),
            "MIXPRE": hp.choice("MIXPRE", [0, 1, 2]),
            "MAXMIX": hp.randint("MAXMIX", -200, 201),
        }

    def normalize_params(self, raw: dict[str, Any]) -> dict[str, Any]:
        return {
            "IMIX": int(raw["IMIX"]),
            "LMIXTAU": bool(raw["LMIXTAU"]),
            "NELMDL": int(raw["NELMDL"]),
            "AMIX": round(float(raw["AMIX"]), 3),
            "BMIX": round(float(raw["BMIX"]), 3),
            "AMIN": round(float(raw["AMIN"]), 3),
            "WC": int(raw["WC"]),
            "MIXPRE": int(raw["MIXPRE"]),
            "MAXMIX": int(raw["MAXMIX"]),
        }

    def render_best(
        self,
        base_input: str,
        params: dict[str, Any],
        max_steps: int,
        **kwargs: Any,
    ) -> str:
        return render_incar(
            base_input,
            params=params,
            nelm=max_steps,
            metagga=kwargs.get("metagga"),
        )

    def prepare_trial(
        self,
        work_dir: Path,
        base_input: str,
        params: dict[str, Any],
        max_steps: int,
        **kwargs: Any,
    ) -> Path:
        incar_path = work_dir / "INCAR"
        incar_path.write_text(
            self.render_best(base_input, params=params, max_steps=max_steps, **kwargs),
            encoding="utf-8",
        )
        return incar_path

    def parse_output(
        self,
        work_dir: Path,
        params: dict[str, Any],
        **kwargs: Any,
    ) -> SCFTrajectory:
        osz_path = work_dir / "OSZICAR"
        rows = parse_oszicar(osz_path) if osz_path.exists() else []
        out_info = verify_outcar(
            work_dir / "OUTCAR",
            expected_metagga=kwargs.get("metagga"),
            expected_species=kwargs.get("expected_species"),
            expected_imix=params["IMIX"],
            expected_lmixtau=params["LMIXTAU"],
        )
        final_e = rows[-1]["E"] if rows else None
        return SCFTrajectory(
            rows=rows,
            converged=bool(out_info["converged"]),
            verified=bool(out_info["ok"]),
            reasons=list(out_info["reasons"]),
            final_energy=final_e,
        )
