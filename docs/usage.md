# CLI & Python API

## Command-Line Interface

```bash
scftune run --work-dir ./qe_job --backend auto --objective smooth_log --max-evals 15 --max-steps 40
scftune analyze OSZICAR --backend vasp --max-steps 100
scftune analyze scf.out --backend qe --max-steps 40
scftune verify OUTCAR --metagga TPSS --species C --imix 4
```

Outputs (`trials.csv`, `best_params.json`, and updated solver inputs `INCAR.best`, `scf.in.best`, `pyscf.best.json`, `scf.abi.best`, `scf.inp.best`) are written to `--output-dir` (default: `<work-dir>/scftune_out`).

## Python API

```python
from scftune import compute_trajectory_metrics, optimize_mixing, parse_oszicar

rows = parse_oszicar("OSZICAR")
metrics = compute_trajectory_metrics(rows)

best = optimize_mixing(
    work_dir="./qe_job",
    backend="auto",
    mode="smooth_log",
    max_evals=15,
    nelm=40,
    eval_baseline=True,
    energy_tol_ev=1.0e-3,
    cmd="pw.x -in scf.in",
)
```
