# Objective Functions & Safeguards

For converged trials satisfying the ground-state consistency guard ($|E - E_{\min}| \le \mathrm{energy\_tol\_ev}$):

| Mode | Objective Formula | Intended Regime |
|---|---|---|
| `smooth_log` | $N_{\mathrm{SCF}} + 4.0\min(15, P_\uparrow(\|\Delta E\|)) + 2.0\min(10, P_\uparrow(\mathrm{rms}_c)) + 2.0\min(5, \mathrm{RMSE}_{\mathrm{lin}})$ | Balanced iteration count and monotonic semilog decay |
| `zero_osc` | $N_{\mathrm{SCF}} + 10.0\min(15, P_\uparrow(\|\Delta E\|)) + 6.0\min(10, P_\uparrow(\mathrm{rms}_c)) + 2.0\min(5, \mathrm{RMSE}_{\mathrm{lin}})$ | Strict suppression of energy and density oscillations |
| `sci_only` | $N_{\mathrm{SCF}}$ | Minimum iteration count |
| `wall_time` | $t_{\mathrm{wall}}$ (s) | Minimum solver wall time |
| `hybrid` | $t_{\mathrm{wall}} + 2.0\min(15, P_\uparrow(\|\Delta E\|)) + 1.0\min(10, P_\uparrow(\mathrm{rms}_c))$ | Fast wall time without SCF instability |

Unconverged runs are scored smoothly via their final 5-step median log residual $\log_{10}|\Delta E_{\mathrm{tail}}|$, while wrong-branch electronic states receive penalty `250.0 + cost` and `wrong_state=True`.
