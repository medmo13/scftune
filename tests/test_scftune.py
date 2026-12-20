"""Unit, CLI, multi-backend, and mock-runner integration tests for scftune."""

from __future__ import annotations

import json
import math
from pathlib import Path

from scftune import (
    BACKENDS,
    __version__,
    compute_loss,
    compute_trajectory_metrics,
    detect_backend,
    optimize_mixing,
    parse_oszicar,
    render_incar,
    verify_outcar,
)
from scftune.backends.abinit import parse_abinit_output, render_abinit_input
from scftune.backends.cp2k import parse_cp2k_output, render_cp2k_input
from scftune.backends.qe import parse_qe_output, render_qe_input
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

SAMPLE_QE_INPUT = """&CONTROL
  calculation = 'scf'
/
&SYSTEM
  nat = 1, ntyp = 1, ecutwfc = 30.0
/
&ELECTRONS
  mixing_beta = 0.7
  mixing_mode = 'plain'
/
"""

SAMPLE_QE_OUTPUT = """
     iteration #  1     ecut=    30.00 Ry     beta= 0.30
     total energy              =    -100.00000000 Ry
     estimated scf accuracy    <       0.10000000 Ry
     iteration #  2     ecut=    30.00 Ry     beta= 0.30
     total energy              =    -100.50000000 Ry
     estimated scf accuracy    <       0.01000000 Ry
     iteration #  3     ecut=    30.00 Ry     beta= 0.30
     total energy              =    -100.50500000 Ry
     estimated scf accuracy    <       0.00000100 Ry
     convergence has been achieved in   3 iterations
   JOB DONE.
"""

SAMPLE_ABINIT_OUTPUT = """
 ETOT  1  -10.0000000   0.100E+00   0.500E-01
 ETOT  2  -10.1000000  -0.100E+00   0.500E-02
 ETOT  3  -10.1010000  -0.100E-02   0.100E-06
 At SCF step    3, etot is converged
 Calculation completed.
"""

SAMPLE_CP2K_OUTPUT = """
  Step     Update method      Time    Convergence         Total energy    Change
  ------------------------------------------------------------------------------
     1 P_Mix/Diag. 0.40E+00    0.10     0.10000000     -10.0000000000 -1.00E+00
     2 P_Mix/Diag. 0.40E+00    0.10     0.01000000     -10.1000000000 -1.00E-01
     3 P_Mix/Diag. 0.40E+00    0.10     0.00000100     -10.1001000000 -1.00E-04

  *** SCF run converged in     3 steps ***
"""


def test_version_and_registry() -> None:
    assert __version__ == "0.2.0"
    assert set(BACKENDS) == {"vasp", "qe", "abinit", "cp2k", "pyscf", "siesta", "gpaw", "orca"}


def test_five_objective_modes_and_wrong_state_guard() -> None:
    metrics = {"p_up_de": 2.0, "p_up_rmsc": 1.0, "rmse_lin": 0.5, "tail_log_de": -6.0}
    l_sci = compute_loss("sci_only", True, True, 10, 40, False, 0, metrics, wall_s=4.0)
    l_smooth = compute_loss("smooth_log", True, True, 10, 40, False, 0, metrics, wall_s=4.0)
    l_zero = compute_loss("zero_osc", True, True, 10, 40, False, 0, metrics, wall_s=4.0)
    l_wall = compute_loss("wall_time", True, True, 10, 40, False, 0, metrics, wall_s=4.0)
    l_hyb = compute_loss("hybrid", True, True, 10, 40, False, 0, metrics, wall_s=4.0)

    assert l_sci == 10.0
    assert math.isclose(l_smooth, 10.0 + 8.0 + 2.0 + 1.0)
    assert math.isclose(l_zero, 10.0 + 20.0 + 6.0 + 1.0)
    assert l_wall == 4.0
    assert math.isclose(l_hyb, 4.0 + 4.0 + 1.0)

    l_wrong = compute_loss(
        "smooth_log", True, True, 5, 40, False, 0, metrics, wall_s=1.0, wrong_state=True
    )
    assert l_wrong == 255.0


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
        {"step": 3.0, "E": -11.0, "dE": 1.0e2, "rms_c": 1.0e0},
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


def test_qe_abinit_cp2k_render_parse_and_autodetect(tmp_path: Path) -> None:
    # QE
    qe_txt = render_qe_input(
        SAMPLE_QE_INPUT,
        {"mixing_mode": "TF", "mixing_beta": 0.25, "mixing_ndim": 10, "diagonalization": "david"},
        max_steps=50,
    )
    assert "mixing_mode      = 'TF'" in qe_txt
    assert "electron_maxstep = 50" in qe_txt
    qe_traj = parse_qe_output(SAMPLE_QE_OUTPUT)
    assert qe_traj.converged is True
    assert len(qe_traj.rows) == 3

    # ABINIT
    abi_txt = render_abinit_input(
        "ecut 15\nnstep 20\n",
        {"iscf": 7, "diemac": 120.0, "diemix": 0.35, "npulayit": 8, "iprcel": 45},
        max_steps=60,
    )
    assert "iscf 7" in abi_txt and "nstep 60" in abi_txt
    abi_traj = parse_abinit_output(SAMPLE_ABINIT_OUTPUT)
    assert abi_traj.converged is True
    assert len(abi_traj.rows) == 3

    # CP2K
    cp2k_base = "&FORCE_EVAL\n  &DFT\n    &SCF\n      MAX_SCF 25\n    &END SCF\n  &END DFT\n"
    cp2k_base += "&END FORCE_EVAL\n"
    cp2k_txt = render_cp2k_input(
        cp2k_base,
        {"method": "BROYDEN_MIXING", "alpha": 0.2, "beta": 0.8, "nbuffer": 8, "nskip": 1},
        max_steps=45,
    )
    assert "METHOD BROYDEN_MIXING" in cp2k_txt and "MAX_SCF 45" in cp2k_txt
    cp2k_traj = parse_cp2k_output(SAMPLE_CP2K_OUTPUT)
    assert cp2k_traj.converged is True
    assert len(cp2k_traj.rows) == 3

    # Auto-detect directories
    qe_dir = tmp_path / "qe_job"
    qe_dir.mkdir()
    (qe_dir / "scf.in").write_text(SAMPLE_QE_INPUT, encoding="utf-8")
    assert detect_backend(qe_dir).name == "qe"

    pyscf_dir = tmp_path / "pyscf_job"
    pyscf_dir.mkdir()
    (pyscf_dir / "pyscf.json").write_text('{"atom": "H 0 0 0; H 0 0 0.74"}\n', encoding="utf-8")
    assert detect_backend(pyscf_dir).name == "pyscf"


def test_optimize_mixing_vasp_and_qe_mock_and_cli(tmp_path: Path, capsys) -> None:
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
        backend="auto",
        mode="smooth_log",
        max_evals=5,
        nelm=40,
        metagga="TPSS",
        expected_species=["C"],
        runner=mock_vasp,
        seed=7,
    )
    assert res["backend"] == "vasp"
    assert res["converged"] is True
    assert (out_dir / "INCAR.best").exists()

    # QE mock end-to-end
    qe_work = tmp_path / "qe_work"
    qe_work.mkdir()
    (qe_work / "scf.in.template").write_text(SAMPLE_QE_INPUT, encoding="utf-8")

    def mock_qe(run_dir: Path) -> int:
        (run_dir / "scf.out").write_text(SAMPLE_QE_OUTPUT, encoding="utf-8")
        return 0

    qe_res = optimize_mixing(
        work_dir=qe_work,
        backend="auto",
        mode="smooth_log",
        max_evals=4,
        nelm=50,
        runner=mock_qe,
        seed=3,
    )
    assert qe_res["backend"] == "qe"
    assert qe_res["converged"] is True
    assert qe_res["baseline"] is not None
    assert (qe_work / "scftune_out" / "scf.in.best").exists()

    # Ground-state energy guard: reject +1.5 eV excited branch even if 1 step faster
    gs_work = tmp_path / "gs_guard"
    gs_work.mkdir()
    (gs_work / "INCAR_in").write_text("SYSTEM = gs\nEDIFF = 1e-6\n", encoding="utf-8")

    def mock_gs(run_dir: Path) -> int:
        incar = (run_dir / "INCAR").read_text(encoding="utf-8")
        excited = "IMIX = 1" in incar
        e_fin = "-0.10000000E+02" if excited else "-0.12000000E+02"
        osz = [
            "DAV:   1    -0.08000000E+02    0.10E+01   0.1E+00   10   0.1E+00",
            f"DAV:   2    {e_fin}   -0.10E-06   0.1E-06   10   0.1E-03   0.1E-03",
        ]
        if not excited:
            osz.append(f"DAV:   3    {e_fin}   -0.10E-07   0.1E-07   10   0.1E-04   0.1E-04")
        (run_dir / "OSZICAR").write_text("\n".join(osz) + "\n", encoding="utf-8")
        imix_val = 1 if excited else 4
        tau_val = "T" if "LMIXTAU = .TRUE." in incar else "F"
        (run_dir / "OUTCAR").write_text(
            f"  METAGGA = TPSS\n  TITEL = PAW_PBE C 08Apr2002\n"
            f"  IMIX   =      {imix_val}    mixing-type\n"
            f"  LMIXTAU = {tau_val}\n"
            "  aborting loop because EDIFF is reached\n"
            "  General timing and accounting\n",
            encoding="utf-8",
        )
        return 0

    gs_res = optimize_mixing(
        work_dir=gs_work,
        backend="vasp",
        mode="smooth_log",
        max_evals=5,
        nelm=40,
        metagga="TPSS",
        expected_species=["C"],
        runner=mock_gs,
        seed=5,
    )
    assert gs_res["wrong_state"] is False
    assert math.isclose(gs_res["final_energy_ev"], -12.0, abs_tol=1e-4)

    assert cli_main(["backends"]) == 0
    backends_out = json.loads(capsys.readouterr().out)
    assert "qe" in backends_out and "pyscf" in backends_out

    assert cli_main(["analyze", str(work / "OSZICAR")]) == 0
    captured = json.loads(capsys.readouterr().out)
    assert "smooth_log_loss" in captured
