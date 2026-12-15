"""Unit, CLI, and mock-runner integration tests for scftune."""

from __future__ import annotations

import json
import math
from pathlib import Path

from scftune import (
    __version__,
    compute_loss,
    compute_trajectory_metrics,
    optimize_mixing,
    parse_oszicar,
    render_incar,
    verify_outcar,
)
from scftune.cli import main as cli_main

SAMPLE_OSZICAR = """       N       E                     dE             d eps       ncg     rms
DAV:   1    -0.12345678E+02    0.10000E+02   -0.500E+01   120   0.100E+01
DAV:   2    -0.14567890E+02   -0.10000E+00   -0.100E+00   120   0.500E+00    0.200E+00
DAV:   3    -0.14667890E+02   -0.10000E-01   -0.100E-01   120   0.100E+00    0.500E-01
DAV:   4    -0.14677890E+02   -0.10000E-02   -0.100E-03   120   0.100E-01    0.500E-02
DAV:   5    -0.14678890E+02   -0.10000E-03   -0.100E-05   120   0.100E-02    0.500E-03
DAV:   6    -0.14678900E+02   -0.10000E-04   -0.100E-07   120   0.100E-03    0.500E-04
   1 F= -.14678900E+02 E0= -.14678900E+02  d E =0.000000E+00
"""

SAMPLE_OUTCAR = """ vasp.6.3.0
  METAGGA = TPSS
  PAW_PBE C 08Apr2002
  TITEL  = PAW_PBE C 08Apr2002
  IMIX   =      4    mixing-type
  LMIXTAU = F
  aborting loop because EDIFF is reached
  General timing and accounting informations for this job:
"""


def test_version() -> None:
    assert __version__ == "0.1.0"


def test_parse_oszicar_and_zero_oscillation_metrics(tmp_path: Path) -> None:
    osz = tmp_path / "OSZICAR"
    osz.write_text(SAMPLE_OSZICAR, encoding="utf-8")
    rows = parse_oszicar(osz)
    assert len(rows) == 6
    assert math.isnan(rows[0]["rms_c"])
    assert math.isclose(rows[-1]["rms_c"], 5.0e-5)

    metrics = compute_trajectory_metrics(rows)
    assert metrics["p_up_de"] == 0.0
    assert metrics["p_up_rmsc"] == 0.0

    loss = compute_loss(
        mode="smooth_log",
        converged=True,
        outcar_ok=True,
        sci_dav=len(rows),
        nelm=40,
        early_diverged=False,
        rc=0,
        metrics=metrics,
    )
    assert math.isclose(loss, 6.0, rel_tol=1e-6)


def test_upward_spike_penalty() -> None:
    rows = [
        {"step": 1.0, "E": -10.0, "dE": 1.0, "rms_c": math.nan},
        {"step": 2.0, "E": -11.0, "dE": 1.0e-1, "rms_c": 1.0e-1},
        {"step": 3.0, "E": -11.0, "dE": 1.0e2, "rms_c": 1.0e0},  # +3 dec dE, +1 dec rmsc
        {"step": 4.0, "E": -11.1, "dE": 1.0e-6, "rms_c": 1.0e-3},
    ]
    metrics = compute_trajectory_metrics(rows)
    assert math.isclose(metrics["p_up_de"], 3.0, rel_tol=1e-6)
    assert math.isclose(metrics["p_up_rmsc"], 1.0, rel_tol=1e-6)

    loss_smooth = compute_loss("smooth_log", True, True, 4, 40, False, 0, metrics)
    loss_sci = compute_loss("sci_only", True, True, 4, 40, False, 0, metrics)
    assert loss_sci == 4.0
    assert loss_smooth > 4.0 + 4.0 * 3.0 + 2.0 * 1.0


def test_verify_outcar(tmp_path: Path) -> None:
    outcar = tmp_path / "OUTCAR"
    outcar.write_text(SAMPLE_OUTCAR, encoding="utf-8")

    ok_info = verify_outcar(
        outcar,
        expected_metagga="TPSS",
        expected_species=["C"],
        expected_imix=4,
        expected_lmixtau=False,
    )
    assert ok_info["ok"] is True
    assert ok_info["converged"] is True

    bad_info = verify_outcar(outcar, expected_metagga="SCANL")
    assert bad_info["ok"] is False
    assert any("METAGGA=" in r for r in bad_info["reasons"])


def test_render_incar_conditional_tags() -> None:
    base = "SYSTEM = test\nIMIX = 4\nAMIX = 0.4\nEDIFF = 1e-6\n"
    params = {
        "IMIX": 1,
        "LMIXTAU": True,
        "NELMDL": -2,
        "AMIX": 0.25,
        "BMIX": 1.5,
        "AMIN": 0.1,
        "WC": 500,
        "MIXPRE": 2,
        "MAXMIX": -40,
    }
    rendered = render_incar(base, params=params, nelm=40, metagga="SCAN")
    assert "IMIX = 1" in rendered
    assert "LMIXTAU = .TRUE." in rendered
    assert "NELM = 40" in rendered
    assert "METAGGA = SCAN" in rendered
    assert "WC =" not in rendered


def test_optimize_mixing_mock_runner_and_cli(tmp_path: Path, capsys) -> None:
    work = tmp_path / "vasp_work"
    work.mkdir()
    (work / "INCAR_in").write_text("SYSTEM = mock\nEDIFF = 1e-6\n", encoding="utf-8")

    def mock_vasp(run_dir: Path) -> int:
        incar = (run_dir / "INCAR").read_text(encoding="utf-8")
        fast = "IMIX = 4" in incar
        osz_lines = [
            "DAV:   1    -0.10E+02    0.10E+01   0.1E+00   10   0.1E+00",
            "DAV:   2    -0.11E+02   -0.10E+00   0.1E-01   10   0.1E-01   0.10E+00",
        ]
        if not fast:
            osz_lines.append(
                "DAV:   3    -0.10E+02    0.10E+02   0.1E+00   10   0.1E+00   0.50E+00"
            )
            osz_lines.append(
                "DAV:   4    -0.11E+02   -0.10E-06   0.1E-06   10   0.1E-03   0.10E-03"
            )
        else:
            osz_lines.append(
                "DAV:   3    -0.11E+02   -0.10E-06   0.1E-06   10   0.1E-03   0.10E-03"
            )
        (run_dir / "OSZICAR").write_text("\n".join(osz_lines) + "\n", encoding="utf-8")
        imix_val = 4 if fast else 1
        imix_line = f"  IMIX   =      {imix_val}    mixing-type\n"
        tau_line = "  LMIXTAU = T\n" if "LMIXTAU = .TRUE." in incar else "  LMIXTAU = F\n"
        (run_dir / "OUTCAR").write_text(
            "  METAGGA = TPSS\n  TITEL = PAW_PBE C 08Apr2002\n"
            + imix_line
            + tau_line
            + "  aborting loop because EDIFF is reached\n"
            + "  General timing and accounting\n",
            encoding="utf-8",
        )
        return 0

    out_dir = tmp_path / "bo_out"
    res = optimize_mixing(
        work_dir=work,
        output_dir=out_dir,
        mode="smooth_log",
        max_evals=6,
        nelm=40,
        metagga="TPSS",
        expected_species=["C"],
        runner=mock_vasp,
        seed=7,
    )
    assert res["converged"] is True
    assert (out_dir / "trials.csv").exists()
    assert (out_dir / "best_params.json").exists()
    assert (out_dir / "INCAR.best").exists()

    rc = cli_main(["analyze", str(work / "OSZICAR")])
    assert rc == 0
    captured = json.loads(capsys.readouterr().out)
    assert "smooth_log_loss" in captured
