"""Hyperopt TPE search driver with Trial-0 baseline and ground-state guard."""

from __future__ import annotations

import csv
import functools
import json
import math
import shlex
import subprocess
import time
import warnings
from pathlib import Path
from typing import Any, Callable  # noqa: UP035 (Python 3.8 compatibility)

import numpy as np
from hyperopt import STATUS_OK, Trials, fmin, rand, tpe

from scftune.backends import VASPBackend, get_backend
from scftune.objectives import ObjectiveMode, compute_loss, compute_trajectory_metrics

RunnerFn = Callable[[Path], int]

_COMMON_FIELDS = [
    "trial",
    "backend",
    "loss",
    "converged",
    "verified",
    "wrong_state",
    "sci_steps",
    "wall_s",
    "final_energy_ev",
    "p_up_de",
    "p_up_rmsc",
    "rmse_lin",
    "tail_log_de",
    "params_json",
]


def build_search_space(backend: str = "vasp") -> dict[str, Any]:
    """Build the Hyperopt conditional search space for the selected DFT backend."""
    return get_backend(backend).build_search_space()


def normalize_params(raw: dict[str, Any], backend: str = "vasp") -> dict[str, Any]:
    """Cast sampled Hyperopt dictionary values to canonical solver-ready Python types."""
    return get_backend(backend).normalize_params(raw)


def make_subprocess_runner(cmd: str, stdout_name: str = "scf.out") -> RunnerFn:
    """Create a shell-command DFT runner capturing stdout/stderr inside ``work_dir``."""
    argv = shlex.split(cmd)
    if not argv:
        raise ValueError("cmd cannot be empty")

    def _run(work_dir: Path) -> int:
        with (work_dir / stdout_name).open("w", encoding="utf-8") as fout, (
            work_dir / "scf.err"
        ).open("w", encoding="utf-8") as ferr:
            proc = subprocess.run(argv, cwd=work_dir, stdout=fout, stderr=ferr, check=False)
        return int(proc.returncode)

    return _run


def optimize_mixing(
    work_dir: str | Path,
    output_dir: str | Path | None = None,
    backend: str = "auto",
    mode: ObjectiveMode = "smooth_log",
    max_evals: int = 30,
    nelm: int = 40,
    metagga: str | None = None,
    expected_species: list[str] | None = None,
    vasp_cmd: str | None = None,
    cmd: str | None = None,
    runner: RunnerFn | None = None,
    seed: int = 42,
    w_up: float | None = None,
    w_rmsc: float | None = None,
    w_rmse: float | None = None,
    eval_baseline: bool = True,
    energy_tol_ev: float = 1.0e-3,
    sampler: str = "tpe",
    n_startup_jobs: int = 20,
    ediff: float = 1.0e-6,
) -> dict[str, Any]:
    """Run Hyperopt TPE or random search across SCF mixing parameters for any DFT backend."""
    if sampler not in ("tpe", "random"):
        raise ValueError(f"Unsupported sampler '{sampler}'; choose 'tpe' or 'random'.")
    if max_evals < 1:
        raise ValueError(f"max_evals must be >= 1, got {max_evals!r}.")
    if n_startup_jobs < 0:
        raise ValueError(f"n_startup_jobs must be >= 0, got {n_startup_jobs!r}.")
    if not math.isfinite(ediff) or ediff <= 0.0:
        raise ValueError(f"ediff must be finite and strictly positive, got {ediff!r}.")
    if sampler == "tpe" and max_evals <= n_startup_jobs:
        warnings.warn(
            f"max_evals={max_evals} <= n_startup_jobs={n_startup_jobs}: Hyperopt TPE will only "
            "run random warm-up trials without surrogate modeling. Use max_evals=40-60 or "
            "lower n_startup_jobs.",
            UserWarning,
            stacklevel=2,
        )
    algo = (
        functools.partial(tpe.suggest, n_startup_jobs=n_startup_jobs)
        if sampler == "tpe"
        else rand.suggest
    )
    work_path = Path(work_dir).resolve()
    out_path = Path(output_dir).resolve() if output_dir is not None else work_path / "scftune_out"
    out_path.mkdir(parents=True, exist_ok=True)

    solver = get_backend(backend, work_dir=work_path)
    base_input_path = solver.find_base_input(work_path)
    base_input = base_input_path.read_text(encoding="utf-8")

    launch_cmd = cmd or vasp_cmd or solver.default_cmd
    if runner is not None:
        exec_runner = runner
    elif hasattr(solver, "make_runner"):
        exec_runner = solver.make_runner()
    else:
        stdout_name = "vasp.stdout" if isinstance(solver, VASPBackend) else "scf.out"
        exec_runner = make_subprocess_runner(launch_cmd, stdout_name=stdout_name)

    trials = Trials()
    records: list[dict[str, Any]] = []
    e_min_verified: float | None = None

    def _evaluate_one(trial_idx: int, params: dict[str, Any]) -> dict[str, Any]:
        nonlocal e_min_verified
        solver.prepare_trial(
            work_path,
            base_input=base_input,
            params=params,
            max_steps=nelm,
            metagga=metagga,
        )

        t0 = time.monotonic()
        rc = exec_runner(work_path)
        wall_s = time.monotonic() - t0

        traj = solver.parse_output(
            work_path,
            params=params,
            metagga=metagga,
            expected_species=expected_species,
        )
        sci_steps = len(traj.rows)
        metrics = compute_trajectory_metrics(traj.rows)

        wrong_state = False
        final_e = traj.final_energy
        final_e_valid = final_e is not None and math.isfinite(final_e)
        if traj.converged and traj.verified and final_e_valid:
            if e_min_verified is not None and final_e > e_min_verified + energy_tol_ev:
                wrong_state = True
            else:
                e_min_verified = (
                    final_e if e_min_verified is None else min(e_min_verified, final_e)
                )

        loss = compute_loss(
            mode=mode,
            converged=traj.converged,
            outcar_ok=traj.verified,
            sci_dav=sci_steps,
            nelm=nelm,
            early_diverged=False,
            rc=rc,
            metrics=metrics,
            wall_s=wall_s,
            wrong_state=wrong_state,
            w_up=w_up,
            w_rmsc=w_rmsc,
            w_rmse=w_rmse,
            ediff=ediff,
        )

        rec = {
            "trial": trial_idx,
            "backend": solver.name,
            "loss": round(float(loss), 6),
            "converged": traj.converged,
            "verified": traj.verified,
            "wrong_state": wrong_state,
            "sci_steps": sci_steps,
            "wall_s": round(float(wall_s), 4),
            "final_energy_ev": "" if not final_e_valid else round(float(final_e), 8),
            "p_up_de": round(metrics["p_up_de"], 6),
            "p_up_rmsc": round(metrics["p_up_rmsc"], 6),
            "rmse_lin": round(metrics["rmse_lin"], 6),
            "tail_log_de": round(metrics["tail_log_de"], 6),
            "params_json": json.dumps(params, sort_keys=True),
            "params": params,
            "final_energy": final_e if final_e_valid else None,
            "rc": rc,
            "metrics": metrics,
        }
        records.append(rec)
        return rec

    baseline_rec: dict[str, Any] | None = None
    if eval_baseline:
        baseline_rec = _evaluate_one(0, solver.default_params())

    bo_counter = 0

    def _objective(raw_params: dict[str, Any]) -> dict[str, Any]:
        nonlocal bo_counter
        bo_counter += 1
        params = solver.normalize_params(raw_params)
        rec = _evaluate_one(bo_counter, params)
        return {"loss": float(rec["loss"]), "status": STATUS_OK}

    fmin(
        fn=_objective,
        space=solver.build_search_space(),
        algo=algo,
        max_evals=max_evals,
        trials=trials,
        rstate=np.random.default_rng(seed),
        show_progressbar=False,
    )

    # Final global ground-state audit across all converged & verified trials
    valid_energies = [
        r["final_energy"]
        for r in records
        if r["converged"]
        and r["verified"]
        and r["final_energy"] is not None
        and math.isfinite(r["final_energy"])
    ]
    e_min_global = min(valid_energies) if valid_energies else None
    if e_min_global is not None:
        for r in records:
            fe = r["final_energy"]
            is_wrong = (
                bool(r["converged"] and r["verified"] and fe is not None and math.isfinite(fe))
                and fe > e_min_global + energy_tol_ev
            )
            r["wrong_state"] = is_wrong
            r["loss"] = round(
                float(
                    compute_loss(
                        mode=mode,
                        converged=r["converged"],
                        outcar_ok=r["verified"],
                        sci_dav=r["sci_steps"],
                        nelm=nelm,
                        early_diverged=False,
                        rc=r["rc"],
                        metrics=r["metrics"],
                        wall_s=r["wall_s"],
                        wrong_state=is_wrong,
                        w_up=w_up,
                        w_rmsc=w_rmsc,
                        w_rmse=w_rmse,
                        ediff=ediff,
                    )
                ),
                6,
            )

    csv_path = out_path / "trials.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=_COMMON_FIELDS)
        writer.writeheader()
        for rec in records:
            writer.writerow({k: rec[k] for k in _COMMON_FIELDS})

    candidates = (
        [
            r
            for r in records
            if not r["wrong_state"]
            and (
                e_min_global is None
                or (r["final_energy"] is not None and math.isfinite(r["final_energy"]))
            )
        ]
        or [r for r in records if not r["wrong_state"]]
        or records
    )
    best_rec = min(candidates, key=lambda r: (r["loss"], r["sci_steps"], r["trial"]))

    baseline_summary = None
    sci_reduction_pct = None
    delta_energy_ev = None
    if baseline_rec is not None:
        baseline_summary = {
            "sci_steps": baseline_rec["sci_steps"],
            "converged": baseline_rec["converged"],
            "loss": baseline_rec["loss"],
            "wall_s": baseline_rec["wall_s"],
            "final_energy_ev": baseline_rec["final_energy"],
            "p_up_de": baseline_rec["p_up_de"],
            "p_up_rmsc": baseline_rec["p_up_rmsc"],
            "params": baseline_rec["params"],
        }
        if baseline_rec["sci_steps"] > 0:
            sci_reduction_pct = round(
                100.0
                * (baseline_rec["sci_steps"] - best_rec["sci_steps"])
                / baseline_rec["sci_steps"],
                2,
            )
        if baseline_rec["final_energy"] is not None and best_rec["final_energy"] is not None:
            delta_energy_ev = round(best_rec["final_energy"] - baseline_rec["final_energy"], 8)

    best_payload = {
        "backend": solver.name,
        "mode": mode,
        "max_evals": max_evals,
        "max_steps": nelm,
        "best_trial": best_rec["trial"],
        "best_loss": best_rec["loss"],
        "converged": best_rec["converged"],
        "verified": best_rec["verified"],
        "wrong_state": best_rec["wrong_state"],
        "sci_dav": best_rec["sci_steps"],
        "sci_steps": best_rec["sci_steps"],
        "wall_s": best_rec["wall_s"],
        "final_energy_ev": best_rec["final_energy"],
        "e_min_global_ev": e_min_global,
        "delta_energy_ev": delta_energy_ev,
        "sci_reduction_pct": sci_reduction_pct,
        "p_up_de": best_rec["p_up_de"],
        "p_up_rmsc": best_rec["p_up_rmsc"],
        "rmse_lin": best_rec["rmse_lin"],
        "params": best_rec["params"],
        "baseline": baseline_summary,
    }
    (out_path / "best_params.json").write_text(
        json.dumps(best_payload, indent=2) + "\n", encoding="utf-8"
    )
    (out_path / solver.best_filename).write_text(
        solver.render_best(
            base_input,
            params=best_rec["params"],
            max_steps=nelm,
            metagga=metagga,
        ),
        encoding="utf-8",
    )
    return best_payload
