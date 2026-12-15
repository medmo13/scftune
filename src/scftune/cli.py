"""Command-line interface for scftune."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from scftune import __version__
from scftune.objectives import compute_loss, compute_trajectory_metrics
from scftune.optimizer import optimize_mixing
from scftune.vasp_io import parse_oszicar, verify_outcar


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scftune",
        description="Trajectory-aware Bayesian optimisation for VASP meta-GGA charge mixing.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run Hyperopt TPE mixing optimisation in a VASP directory.")
    p_run.add_argument("--work-dir", type=Path, default=Path("."), help="VASP input directory.")
    p_run.add_argument("--output-dir", type=Path, default=None, help="Output directory.")
    p_run.add_argument(
        "--objective",
        choices=["smooth_log", "sci_only"],
        default="smooth_log",
        help="Optimisation objective (default: smooth_log).",
    )
    p_run.add_argument("--max-evals", type=int, default=30, help="Number of BO evaluations.")
    p_run.add_argument("--nelm", type=int, default=40, help="Electronic step cap per trial.")
    p_run.add_argument("--metagga", type=str, default=None, help="Enforce METAGGA tag.")
    p_run.add_argument("--vasp-cmd", type=str, default="vasp_std", help="VASP launch command.")
    p_run.add_argument("--seed", type=int, default=42, help="Random seed for Hyperopt TPE.")

    p_ana = sub.add_parser("analyze", help="Compute smoothness metrics & losses from an OSZICAR.")
    p_ana.add_argument("oszicar", type=Path, help="Path to OSZICAR or VASP stdout log.")
    p_ana.add_argument("--nelm", type=int, default=100, help="NELM cap for non-convergence loss.")
    p_ana.add_argument(
        "--converged",
        action="store_true",
        help="Mark trajectory as converged (default: inferred from OUTCAR if present, else True).",
    )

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
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "run":
        result = optimize_mixing(
            work_dir=args.work_dir,
            output_dir=args.output_dir,
            mode=args.objective,
            max_evals=args.max_evals,
            nelm=args.nelm,
            metagga=args.metagga,
            vasp_cmd=args.vasp_cmd,
            seed=args.seed,
        )
        print(json.dumps(result, indent=2))
        return 0

    if args.command == "analyze":
        rows = parse_oszicar(args.oszicar)
        if not rows:
            print(f"No DAV steps found in {args.oszicar}", file=sys.stderr)
            return 1
        metrics = compute_trajectory_metrics(rows)
        converged = True if args.converged or len(rows) < args.nelm else False
        smooth = compute_loss(
            mode="smooth_log",
            converged=converged,
            outcar_ok=True,
            sci_dav=len(rows),
            nelm=args.nelm,
            early_diverged=False,
            rc=0,
            metrics=metrics,
        )
        sci_loss = compute_loss(
            mode="sci_only",
            converged=converged,
            outcar_ok=True,
            sci_dav=len(rows),
            nelm=args.nelm,
            early_diverged=False,
            rc=0,
            metrics=metrics,
        )
        payload = {
            "sci_dav": len(rows),
            "converged": converged,
            **{k: round(v, 6) for k, v in metrics.items()},
            "smooth_log_loss": round(smooth, 6),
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
