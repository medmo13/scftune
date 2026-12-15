"""I/O utilities for parsing VASP OSZICAR/OUTCAR logs and rendering INCAR mixing blocks."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

_DAV_RE = re.compile(r"^\s*DAV:\s*(\d+)\s+(\S+)\s+(\S+)\s+\S+\s+\S+\s+\S+(?:\s+(\S+))?")

_MIXING_KEYS = frozenset(
    {
        "IMIX",
        "LMIXTAU",
        "NELMDL",
        "AMIX",
        "BMIX",
        "AMIN",
        "WC",
        "MIXPRE",
        "MAXMIX",
    }
)


def _safe_float(token: str) -> float:
    try:
        return float(token)
    except ValueError:
        return float("nan")


def _clean_element(token: str) -> str:
    """Strip PAW suffix tokens such as ``_pv`` or ``_sv`` from an element symbol."""
    return token.split("_", maxsplit=1)[0].split(".", maxsplit=1)[0]


def parse_oszicar(path: str | Path) -> list[dict[str, float]]:
    """Parse ``DAV:`` lines from a VASP ``OSZICAR`` or stdout log.

    Returns a list of dicts containing ``step``, ``E``, ``dE``, and ``rms_c``.
    """
    text = Path(path).read_text(errors="replace")
    rows: list[dict[str, float]] = []
    for line in text.splitlines():
        match = _DAV_RE.match(line)
        if not match:
            continue
        rows.append(
            {
                "step": float(int(match.group(1))),
                "E": _safe_float(match.group(2)),
                "dE": _safe_float(match.group(3)),
                "rms_c": _safe_float(match.group(4)) if match.group(4) is not None else math.nan,
            }
        )
    return rows


def verify_outcar(
    path: str | Path,
    expected_metagga: str | None = None,
    expected_species: list[str] | None = None,
    expected_imix: int | None = None,
    expected_lmixtau: bool | None = None,
) -> dict[str, Any]:
    """Audit a VASP ``OUTCAR`` for functional, species, mixer tags, and clean finish."""
    outcar_path = Path(path)
    info: dict[str, Any] = {
        "exists": outcar_path.exists(),
        "metagga": None,
        "species": [],
        "imix": None,
        "lmixtau": None,
        "converged": False,
        "clean_finish": False,
        "ok": False,
        "reasons": [],
    }
    if not outcar_path.exists():
        info["reasons"].append("missing_OUTCAR")
        return info

    text = outcar_path.read_text(errors="replace")
    info["converged"] = "aborting loop because EDIFF is reached" in text
    info["clean_finish"] = "General timing and accounting" in text

    for line in text.splitlines():
        if info["metagga"] is None:
            m_meta = re.match(r"^\s*METAGGA\s*=\s*(\S+)", line)
            if m_meta:
                info["metagga"] = m_meta.group(1).upper()
        if info["lmixtau"] is None and "LMIXTAU" in line:
            m_tau = re.search(r"LMIXTAU\s*=\s*([TF])", line)
            if m_tau:
                info["lmixtau"] = m_tau.group(1) == "T"
        if "TITEL" in line:
            m_titel = re.search(r"PAW_\S+\s+([^\s]+)", line)
            if m_titel:
                info["species"].append(_clean_element(m_titel.group(1)))
        if info["imix"] is None:
            m_imix = re.match(r"^\s*IMIX\s*=\s*(\d+)\s+mixing-type", line)
            if m_imix:
                info["imix"] = int(m_imix.group(1))

    if expected_metagga is not None and info["metagga"] != expected_metagga.upper():
        info["reasons"].append(f"METAGGA={info['metagga']}!={expected_metagga.upper()}")
    if expected_species is not None and info["species"] != expected_species:
        info["reasons"].append(f"TITEL={info['species']}!={expected_species}")
    if expected_imix is not None and info["imix"] != expected_imix:
        info["reasons"].append(f"IMIX={info['imix']}!={expected_imix}")
    if expected_lmixtau is not None and info["lmixtau"] != expected_lmixtau:
        info["reasons"].append(f"LMIXTAU={info['lmixtau']}!={expected_lmixtau}")
    if not info["clean_finish"]:
        info["reasons"].append("incomplete_OUTCAR")

    info["ok"] = len(info["reasons"]) == 0
    return info


def render_incar(
    base_incar: str,
    params: dict[str, Any],
    nelm: int | None = None,
    metagga: str | None = None,
) -> str:
    """Return ``base_incar`` with mixing parameters replaced by the candidate vector."""
    strip_keys = set(_MIXING_KEYS)
    if nelm is not None:
        strip_keys.add("NELM")
    if metagga is not None:
        strip_keys.add("METAGGA")

    kept_lines: list[str] = []
    for raw_line in base_incar.splitlines():
        code_part = raw_line.split("#", maxsplit=1)[0].split("!", maxsplit=1)[0]
        if "=" in code_part:
            key = code_part.split("=", maxsplit=1)[0].strip().upper()
            if key in strip_keys:
                continue
        kept_lines.append(raw_line)

    imix = int(params["IMIX"])
    lmixtau_str = ".TRUE." if bool(params["LMIXTAU"]) else ".FALSE."
    nelmdl = int(params["NELMDL"])
    amix = float(params["AMIX"])
    bmix = float(params["BMIX"])
    amin = float(params["AMIN"])

    block: list[str] = []
    if metagga is not None:
        block.append(f"METAGGA = {metagga}")
    if nelm is not None:
        block.append(f"NELM = {int(nelm)}")
    block.extend(
        [
            f"IMIX = {imix}",
            f"LMIXTAU = {lmixtau_str}",
            f"NELMDL = {nelmdl}",
        ]
    )
    if imix == 1:
        block.extend([f"AMIX = {amix:.3f}", f"BMIX = {bmix:.3f}"])
    elif imix == 2:
        block.extend([f"AMIN = {amin:.3f}", f"AMIX = {amix:.3f}", f"BMIX = {bmix:.3f}"])
    elif imix == 4:
        block.extend(
            [
                f"AMIN = {amin:.3f}",
                f"AMIX = {amix:.3f}",
                f"BMIX = {bmix:.3f}",
                f"WC = {int(params['WC'])}",
                f"MIXPRE = {int(params['MIXPRE'])}",
                f"MAXMIX = {int(params['MAXMIX'])}",
            ]
        )
    else:
        raise ValueError(f"Unsupported IMIX={imix}; expected 1, 2, or 4.")

    while kept_lines and not kept_lines[-1].strip():
        kept_lines.pop()

    return "\n".join([*kept_lines, *block]) + "\n"
