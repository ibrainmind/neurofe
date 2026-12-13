"""Reviewer: how far is the response from T(s) as the pulse amplitude grows (SP1000 = 1000)?"""
import numpy as np
from syn_brain.paper.cdc_margins.code import margins as M
from syn_brain.paper.cdc_margins.experiments.s2_validate import ivp_pulse
for name, (m, p) in M.STUDY_POINTS.items():
    t = M.theta_for(m); x0 = M.active_equilibrium(t, p); q = M.loop(t, x0)
    _, yT = M.pulse_response(*M.T_E(q), 0.3, 1e-4, 0.01)
    _, y0 = ivp_pulse(t, p, x0, 0.0, 0.01)
    row = []
    for amp in (10, 50, 100, 250, 1000):
        _, y = ivp_pulse(t, p, x0, amp, 0.01)
        row.append(f"{amp}:{np.linalg.norm((y - y0) / amp - yT) / np.linalg.norm(yT):.3f}")
    print(name, "k =", round(t["k"], 2), " ".join(row))
