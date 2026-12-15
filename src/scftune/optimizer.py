"""Hyperopt TPE search driver for VASP meta-GGA charge-mixing parameters."""

from __future__ import annotations

import csv
import json
import shlex
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from hyperopt import STATUS_OK, Trials, fmin, hp, tpe

from scftune.objectives import ObjectiveMode, compute_loss, compute_trajectory_metrics
from scftune.vasp_io import parse_oszicar, render_incar, verify_outcar

RunnerFn = Callable[[Path], int]

_TRIAL_FIELDS = [
    "trial",
    "loss",
    "converged",
    "sci_dav",
    "p_up_de",
    "p_up_rmsc",
    "rmse_lin",
    "tail_log_de",
    "imix",
    "lmixtau",
    "nelmdl",
    "amix",
    "bmix",
    "amin",
    "wc",
    "mixpre",
    "maxmix",
]


def build_search_space() -> dict[str, Any]:
    """Build the 9-parameter Hyperopt conditional VASP charge-mixing search space."""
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


def normalize_params(raw: dict[str, Any]) -> dict[str, Any]:
    """Cast sampled Hyperopt dictionary values to canonical VASP-ready Python types."""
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


def make_subprocess_runner(vasp_cmd: str = "vasp_std") -> RunnerFn:
    """Create a shell-command VASP runner capturing stdout/stderr inside ``work_dir``."""
    argv = shlex.split(vasp_cmd)
    if not argv:
        raise ValueError("vasp_cmd cannot be empty")

    def _run(work_dir: Path) -> int:
        with (
            (work_dir / "vasp.stdout").open("w", encoding="utf-8") as fout,
            (work_dir / "vasp.stderr").open("w", encoding="utf-8") as ferr,
        ):
            proc = subprocess.run(argv, cwd=work_dir, stdout=fout, stderr=ferr, check=False)
        return int(proc.returncode)

    return _run


def optimize_mixing(
    work_dir: str | Path,
    output_dir: str | Path | None = None,
    mode: ObjectiveMode = "smooth_log",
    max_evals: int = 30,
    nelm: int = 40,
    metagga: str | None = None,
    expected_species: list[str] | None = None,
    vasp_cmd: str = "vasp_std",
    runner: RunnerFn | None = None,
    seed: int = 42,
    w_up: float = 4.0,
    w_rmsc: float = 2.0,
    w_rmse: float = 2.0,
) -> dict[str, Any]:
    """Run Hyperopt TPE optimisation over VASP mixing parameters.

    ``work_dir`` must contain a template ``INCAR`` (or ``INCAR_in``) along with the
    static calculation inputs needed by ``runner``. Outputs ``trials.csv``,
    ``best_params.json``, and ``INCAR.best`` are written to ``output_dir``.
    """
    work_path = Path(work_dir).resolve()
    out_path = Path(output_dir).resolve() if output_dir is not None else work_path / "scftune_out"
    out_path.mkdir(parents=True, exist_ok=True)

    template_path = work_path / "INCAR_in"
    if not template_path.exists():
        template_path = work_path / "INCAR"
    if not template_path.exists():
        raise FileNotFoundError(f"Expected template INCAR or INCAR_in in {work_path}")
    base_incar = template_path.read_text(encoding="utf-8")

    exec_runner = runner if runner is not None else make_subprocess_runner(vasp_cmd)
    trials = Trials()
    records: list[dict[str, Any]] = []

    def _objective(raw_params: dict[str, Any]) -> dict[str, Any]:
        trial_idx = len(records) + 1
        params = normalize_params(raw_params)
        incar_text = render_incar(base_incar, params=params, nelm=nelm, metagga=metagga)
        (work_path / "INCAR").write_text(incar_text, encoding="utf-8")

        rc = exec_runner(work_path)
        osz_path = work_path / "OSZICAR"
        rows = parse_oszicar(osz_path) if osz_path.exists() else []
        sci_dav = len(rows)
        out_info = verify_outcar(
            work_path / "OUTCAR",
            expected_metagga=metagga,
            expected_species=expected_species,
            expected_imix=params["IMIX"],
            expected_lmixtau=params["LMIXTAU"],
        )
        converged = bool(out_info["converged"])
        outcar_ok = bool(out_info["ok"])
        metrics = compute_trajectory_metrics(rows)
        loss = compute_loss(
            mode=mode,
            converged=converged,
            outcar_ok=outcar_ok,
            sci_dav=sci_dav,
            nelm=nelm,
            early_diverged=False,
            rc=rc,
            metrics=metrics,
            w_up=w_up,
            w_rmsc=w_rmsc,
            w_rmse=w_rmse,
        )

        rec = {
            "trial": trial_idx,
            "loss": round(float(loss), 6),
            "converged": converged,
            "sci_dav": sci_dav,
            "p_up_de": round(metrics["p_up_de"], 6),
            "p_up_rmsc": round(metrics["p_up_rmsc"], 6),
            "rmse_lin": round(metrics["rmse_lin"], 6),
            "tail_log_de": round(metrics["tail_log_de"], 6),
            "imix": params["IMIX"],
            "lmixtau": params["LMIXTAU"],
            "nelmdl": params["NELMDL"],
            "amix": params["AMIX"],
            "bmix": params["BMIX"],
            "amin": params["AMIN"],
            "wc": params["WC"],
            "mixpre": params["MIXPRE"],
            "maxmix": params["MAXMIX"],
            "params": params,
        }
        records.append(rec)
        return {"loss": float(loss), "status": STATUS_OK}

    fmin(
        fn=_objective,
        space=build_search_space(),
        algo=tpe.suggest,
        max_evals=max_evals,
        trials=trials,
        rstate=np.random.default_rng(seed),
        show_progressbar=False,
    )

    csv_path = out_path / "trials.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=_TRIAL_FIELDS)
        writer.writeheader()
        for rec in records:
            writer.writerow({k: rec[k] for k in _TRIAL_FIELDS})

    best_rec = min(records, key=lambda r: (r["loss"], r["sci_dav"], r["trial"]))
    best_payload = {
        "mode": mode,
        "max_evals": max_evals,
        "nelm": nelm,
        "best_trial": best_rec["trial"],
        "best_loss": best_rec["loss"],
        "converged": best_rec["converged"],
        "sci_dav": best_rec["sci_dav"],
        "p_up_de": best_rec["p_up_de"],
        "p_up_rmsc": best_rec["p_up_rmsc"],
        "rmse_lin": best_rec["rmse_lin"],
        "params": best_rec["params"],
    }
    (out_path / "best_params.json").write_text(
        json.dumps(best_payload, indent=2) + "\n", encoding="utf-8"
    )
    (out_path / "INCAR.best").write_text(
        render_incar(base_incar, params=best_rec["params"], nelm=nelm, metagga=metagga),
        encoding="utf-8",
    )
    return best_payload
