"""Reviewer: test the worker's settling attribution for node.py's 2% residual at the balanced point.
Euler (node.py update, numpy) started (i) at the exact equilibrium, (ii) after node.py's 1500 ms settle from 0,
(iii) after 6000 ms settle; central-difference small-pulse response vs the Euler-map linearisation."""
import numpy as np
from syn_brain.paper.cdc_margins.code import margins as M
from syn_brain.paper.cdc_margins.experiments.s2_validate import euler_linear_prediction
m, p = 1.0, 150.0; t = M.theta_for(m); k = t["k"]; dt = 1e-4
xs = M.active_equilibrium(t, p)
def run(x, amp, n_ms=300):
    out = []
    for ms in range(n_ms):
        uE = k * amp if ms < 10 else 0.0
        for _ in range(10):
            x = x + dt * M.rhs(x, t, p, uE=uE)
        out.append(5e-4 * (x[1] - x[2]))
    return np.array(out)
ye = euler_linear_prediction(t, xs, p, 300)
def settle(ms):
    x = np.zeros(6)
    for _ in range(ms * 10): x = x + dt * M.rhs(x, t, p)
    return x
for lab, x0 in (("exact eq", xs), ("settle 1500", settle(1500)), ("settle 6000", settle(6000))):
    r = (run(x0, 0.5) - run(x0, -0.5)) / 1.0
    print(lab, "v-v*", float(x0[1]-x0[2]-(xs[1]-xs[2])), "relL2 vs Euler-lin", np.linalg.norm(r - ye) / np.linalg.norm(ye))
