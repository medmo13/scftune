"""Trajectory smoothness metrics and multi-mode SCF optimisation objectives."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np

ObjectiveMode = Literal["smooth_log", "sci_only", "zero_osc", "wall_time", "hybrid"]

_DEFAULT_WEIGHTS: dict[str, tuple[float, float, float]] = {
    "smooth_log": (4.0, 2.0, 2.0),
    "zero_osc": (10.0, 6.0, 2.0),
}


def clamp_log10_abs(val: float) -> float:
    """Compute ``log10(clamp(|val|, 1e-10, 1e12))``, returning ``12.0`` for NaN/Inf."""
    if math.isnan(val) or math.isinf(val):
        return 12.0
    clamped = min(1.0e12, max(1.0e-10, abs(val)))
    return math.log10(clamped)


def compute_trajectory_metrics(rows: list[dict[str, float]]) -> dict[str, float]:
    """Compute semilog oscillation and tail metrics from parsed SCF trajectory rows.

    Returns ``p_up_de``, ``p_up_rmsc``, ``rmse_lin``, and ``tail_log_de``.
    """
    y = [clamp_log10_abs(row["dE"]) for row in rows]
    p_up_de = sum(max(0.0, y[i] - y[i - 1]) for i in range(2, len(y)))

    rmsc_vals = [
        clamp_log10_abs(row["rms_c"])
        for row in rows
        if not math.isnan(row["rms_c"]) and not math.isinf(row["rms_c"]) and row["rms_c"] > 0.0
    ]
    p_up_rmsc = sum(max(0.0, rmsc_vals[i] - rmsc_vals[i - 1]) for i in range(1, len(rmsc_vals)))

    y_tail = y[1:]  # exclude initial eigenvalue residual at step 1
    if len(y_tail) >= 3:
        line = np.linspace(y_tail[0], y_tail[-1], len(y_tail))
        rmse_lin = float(np.sqrt(np.mean((np.asarray(y_tail) - line) ** 2)))
    else:
        rmse_lin = 0.0

    tail_slice = y[-5:] if y else [12.0]
    tail_log_de = float(np.median(tail_slice))

    return {
        "p_up_de": float(p_up_de),
        "p_up_rmsc": float(p_up_rmsc),
        "rmse_lin": float(rmse_lin),
        "tail_log_de": tail_log_de,
    }


def compute_loss(
    mode: ObjectiveMode,
    converged: bool,
    outcar_ok: bool,
    sci_dav: int,
    nelm: int,
    early_diverged: bool,
    rc: int,
    metrics: dict[str, float],
    wall_s: float = 0.0,
    wrong_state: bool = False,
    w_up: float | None = None,
    w_rmsc: float | None = None,
    w_rmse: float | None = None,
) -> float:
    """Evaluate any supported optimisation objective with ground-state guard."""
    if wrong_state:
        tail = float(wall_s) if mode in ("wall_time", "hybrid") else float(sci_dav)
        return 250.0 + tail

    clean_unconv = early_diverged or (rc == 0 and outcar_ok)
    if mode == "sci_only":
        if converged and outcar_ok:
            return float(sci_dav)
        if clean_unconv:
            return float(nelm)
        return 100.0

    if mode in ("smooth_log", "zero_osc"):
        def_up, def_rmsc, def_rmse = _DEFAULT_WEIGHTS[mode]
        up_w = def_up if w_up is None else float(w_up)
        rmsc_w = def_rmsc if w_rmsc is None else float(w_rmsc)
        rmse_w = def_rmse if w_rmse is None else float(w_rmse)
        if converged and outcar_ok:
            return (
                float(sci_dav)
                + up_w * min(15.0, metrics["p_up_de"])
                + rmsc_w * min(10.0, metrics["p_up_rmsc"])
                + rmse_w * min(5.0, metrics["rmse_lin"])
            )
        if clean_unconv:
            res_gap = max(0.0, metrics["tail_log_de"] - (-6.0))
            osc_pen = min(40.0, 1.5 * metrics["p_up_de"] + 0.75 * metrics["p_up_rmsc"])
            div_pen = 30.0 if early_diverged else 0.0
            return 150.0 + 5.0 * res_gap + osc_pen + div_pen
        return 350.0

    if mode == "wall_time":
        if converged and outcar_ok:
            return float(wall_s)
        if clean_unconv:
            return max(300.0, 5.0 * float(wall_s))
        return 1000.0

    if mode == "hybrid":
        if converged and outcar_ok:
            return (
                float(wall_s)
                + 2.0 * min(15.0, metrics["p_up_de"])
                + 1.0 * min(10.0, metrics["p_up_rmsc"])
            )
        if clean_unconv:
            return max(300.0, 5.0 * float(wall_s)) + min(40.0, 1.5 * metrics["p_up_de"])
        return 1000.0

    raise ValueError(f"Unknown objective mode: {mode!r}")
