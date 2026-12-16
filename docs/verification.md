# Verification & Live Benchmarks

## Unit Tests & Linter

```bash
ruff check .
pytest -q
```

## Live Cross-Code Results (`v0.1.2`)

- **Quantum ESPRESSO (`pw.x` 6.7, BCC Cr `nspin=2`)**: Reduces SCF count from `13` to **`10` steps (`-23.1%`)** and wall time from `13.54 s` to `11.30 s` (`local-TF`, $\beta=0.71$, `ndim=4`), eliminating density spikes ($P_\uparrow(\mathrm{rms}_c): 0.27 \to 0.00$) with `|ΔE| = 0.00 eV`.
- **PySCF (`2.15.1`, open-shell `Cr2` UKS `r2SCAN/def2-svp`)**: Reduces steps `13 -> 12` (`9.07 s -> 7.89 s`), achieves `4.4x` smoother convergence (`1.20 -> 0.27`, `|ΔE| = 2.0e-8 eV`), and automatically rejects a `+1.495 eV` excited electronic branch.
- **VASP (`benchmarks/`)**: Includes 36-case HPC tables, A/B Smooth-Log vs. SCI-only comparisons, and 19-case meta-GGA stress results.
