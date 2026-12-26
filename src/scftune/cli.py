"""Command-line interface for scftune."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from scftune import __version__
from scftune.backends import BACKENDS, get_backend
from scftune.objectives import compute_loss, compute_trajectory_metrics
from scftune.optimizer import optimize_mixing
from scftune.vasp_io import verify_outcar

_OBJECTIVE_CHOICES = ["smooth_log", "sci_only", "zero_osc", "wall_time", "hybrid"]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scftune",
        description="Universal trajectory-aware Bayesian optimisation for DFT SCF mixing.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run Hyperopt TPE mixing optimisation in a DFT directory.")
    p_run.add_argument("--work-dir", type=Path, default=Path("."), help="DFT input directory.")
    p_run.add_argument("--output-dir", type=Path, default=None, help="Output directory.")
    p_run.add_argument(
        "--backend",
        choices=["auto", *BACKENDS.keys()],
        default="auto",
        help="DFT solver backend (default: auto-detect from work-dir).",
    )
    p_run.add_argument(
        "--objective",
        choices=_OBJECTIVE_CHOICES,
        default="smooth_log",
        help="Optimisation objective (default: smooth_log).",
    )
    p_run.add_argument("--max-evals", type=int, default=30, help="Number of BO evaluations.")
    p_run.add_argument(
        "--max-steps", "--nelm", dest="max_steps", type=int, default=40, help="Max SCF steps/trial."
    )
    p_run.add_argument("--metagga", type=str, default=None, help="Enforce METAGGA tag (VASP).")
    p_run.add_argument(
        "--cmd", "--vasp-cmd", dest="cmd", type=str, default=None, help="Launch cmd."
    )
    p_run.add_argument(
        "--preset",
        choices=["default", "hybrid", "slab", "magnetic"],
        default="default",
        help="Functional/system preset (hybrid, slab, magnetic, or default).",
    )
    p_run.add_argument(
        "--sampler",
        choices=["tpe", "random"],
        default="tpe",
        help="Search algorithm: tpe (Bayesian optimisation) or random baseline (default: tpe).",
    )
    p_run.add_argument(
        "--n-startup-jobs",
        type=int,
        default=20,
        help="Number of initial random warm-up trials for Hyperopt TPE (default: 20).",
    )
    p_run.add_argument(
        "--ediff",
        type=float,
        default=1.0e-6,
        help="Electronic convergence target (eV) used in unconverged residual gap (default: 1e-6).",
    )
    p_run.add_argument("--seed", type=int, default=42, help="Random seed for Hyperopt.")
    p_run.add_argument("--w-up", type=float, default=None, help="Override upward dE weight.")
    p_run.add_argument("--w-rmsc", type=float, default=None, help="Override upward rms(c) weight.")
    p_run.add_argument(
        "--w-rmse", type=float, default=None, help="Override log-linear RMSE weight."
    )
    p_run.add_argument(
        "--no-baseline", action="store_true", help="Skip Trial-0 default baseline evaluation."
    )
    p_run.add_argument(
        "--energy-tol",
        type=float,
        default=1.0e-3,
        help="Ground-state tolerance in eV (default: 1e-3 eV).",
    )

    p_ana = sub.add_parser("analyze", help="Compute smoothness metrics & losses from a DFT log.")
    p_ana.add_argument("log_file", type=Path, help="Path to OSZICAR or DFT stdout log.")
    p_ana.add_argument(
        "--backend",
        choices=list(BACKENDS.keys()),
        default="vasp",
        help="Log parser format (default: vasp).",
    )
    p_ana.add_argument(
        "--max-steps", "--nelm", dest="max_steps", type=int, default=100, help="Max SCF step cap."
    )
    p_ana.add_argument(
        "--ediff",
        type=float,
        default=1.0e-6,
        help="Electronic convergence target (eV) used in unconverged residual gap (default: 1e-6).",
    )
    p_ana.add_argument("--converged", action="store_true", help="Force converged=True.")

    p_ver = sub.add_parser("verify", help="Audit a VASP OUTCAR for functional, species & mixer.")
    p_ver.add_argument("outcar", type=Path, help="Path to OUTCAR.")
    p_ver.add_argument("--metagga", type=str, default=None, help="Expected METAGGA value.")
    p_ver.add_argument(
        "--species",
        nargs="+",
        default=None,
        help="Expected ordered atomic species symbols from TITEL.",
    )
    p_ver.add_argument("--imix", type=int, default=None, help="Expected IMIX integer.")

    sub.add_parser("backends", help="List supported DFT backends and local availability.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "backends":
        summary = {}
        for name in BACKENDS:
            inst = get_backend(name)
            summary[name] = {
                "available": bool(inst.is_available()),
                "default_cmd": inst.default_cmd,
            }
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "run":
        preset_defaults = {
            "default": (None, None, None),
            "hybrid": (6.0, 3.0, None),
            "slab": (8.0, 4.0, None),
            "magnetic": (6.0, 4.0, None),
        }
        p_up, p_rmsc, p_rmse = preset_defaults[args.preset]
        w_up = args.w_up if args.w_up is not None else p_up
        w_rmsc = args.w_rmsc if args.w_rmsc is not None else p_rmsc
        w_rmse = args.w_rmse if args.w_rmse is not None else p_rmse
        result = optimize_mixing(
            work_dir=args.work_dir,
            output_dir=args.output_dir,
            backend=args.backend,
            mode=args.objective,
            max_evals=args.max_evals,
            nelm=args.max_steps,
            metagga=args.metagga,
            cmd=args.cmd,
            seed=args.seed,
            w_up=w_up,
            w_rmsc=w_rmsc,
            w_rmse=w_rmse,
            eval_baseline=not args.no_baseline,
            energy_tol_ev=args.energy_tol,
            sampler=args.sampler,
            n_startup_jobs=args.n_startup_jobs,
            ediff=args.ediff,
        )
        print(json.dumps(result, indent=2))
        return 0

    if args.command == "analyze":
        backend_inst = get_backend(args.backend)
        if args.backend == "vasp":
            from scftune.vasp_io import parse_oszicar

            rows = parse_oszicar(args.log_file)
            converged = True if args.converged or (rows and len(rows) < args.max_steps) else False
        elif args.backend == "qe":
            from scftune.backends.qe import parse_qe_output

            traj = parse_qe_output(args.log_file.read_text(errors="replace"))
            rows, converged = traj.rows, args.converged or traj.converged
        elif args.backend == "abinit":
            from scftune.backends.abinit import parse_abinit_output

            traj = parse_abinit_output(args.log_file.read_text(errors="replace"))
            rows, converged = traj.rows, args.converged or traj.converged
        elif args.backend == "cp2k":
            from scftune.backends.cp2k import parse_cp2k_output

            traj = parse_cp2k_output(args.log_file.read_text(errors="replace"))
            rows, converged = traj.rows, args.converged or traj.converged
        elif args.backend == "siesta":
            from scftune.backends.siesta import parse_siesta_output

            traj = parse_siesta_output(args.log_file.read_text(errors="replace"))
            rows, converged = traj.rows, args.converged or traj.converged
        elif args.backend == "gpaw":
            from scftune.backends.gpaw_backend import parse_gpaw_output

            traj = parse_gpaw_output(args.log_file.read_text(errors="replace"))
            rows, converged = traj.rows, args.converged or traj.converged
        elif args.backend == "orca":
            from scftune.backends.orca import parse_orca_output

            traj = parse_orca_output(args.log_file.read_text(errors="replace"))
            rows, converged = traj.rows, args.converged or traj.converged
        elif args.backend == "pyscf":
            data = json.loads(args.log_file.read_text(encoding="utf-8"))
            rows = list(data.get("rows", []))
            converged = args.converged or bool(data.get("converged", False))
        else:
            traj = backend_inst.parse_output(args.log_file.parent, params={})
            rows, converged = traj.rows, args.converged or traj.converged

        if not rows:
            print(f"No SCF steps found in {args.log_file}", file=sys.stderr)
            return 1
        metrics = compute_trajectory_metrics(rows)
        smooth = compute_loss(
            mode="smooth_log",
            converged=converged,
            outcar_ok=True,
            sci_dav=len(rows),
            nelm=args.max_steps,
            early_diverged=False,
            rc=0,
            metrics=metrics,
            ediff=args.ediff,
        )
        zero_osc = compute_loss(
            mode="zero_osc",
            converged=converged,
            outcar_ok=True,
            sci_dav=len(rows),
            nelm=args.max_steps,
            early_diverged=False,
            rc=0,
            metrics=metrics,
            ediff=args.ediff,
        )
        sci_loss = compute_loss(
            mode="sci_only",
            converged=converged,
            outcar_ok=True,
            sci_dav=len(rows),
            nelm=args.max_steps,
            early_diverged=False,
            rc=0,
            metrics=metrics,
        )
        payload = {
            "backend": args.backend,
            "sci_steps": len(rows),
            "converged": converged,
            **{k: round(v, 6) for k, v in metrics.items()},
            "smooth_log_loss": round(smooth, 6),
            "zero_osc_loss": round(zero_osc, 6),
            "sci_only_loss": round(sci_loss, 6),
        }
        print(json.dumps(payload, indent=2))
        return 0

    if args.command == "verify":
        info = verify_outcar(
            args.outcar,
            expected_metagga=args.metagga,
            expected_species=args.species,
            expected_imix=args.imix,
        )
        print(json.dumps(info, indent=2))
        return 0 if info["ok"] else 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
