"""Reviewer scratch: finite-difference step sensitivity of the Laplace Fisher / SE(m_F) at the MAP (teacher 26
flagged by r1_line.py) and for a control (teacher 0)."""
import json, numpy as np
from syn_brain.paper.cdc_margins.experiments import s4_precision as s4
maps = {}
for G in range(4):
    p = json.load(open(s4.PARTS / f"post_{G}.json"))
    for j, t in enumerate(p["tidx"]):
        maps[t] = (np.array(p["map"][j]), p["laplace"][j]["se"]["m_F"])
gain = s4._gain(); st = s4.stims_for("RICH", s4.P_POINT)
for t in (26, 0, 15):
    row, se_rep = maps[t]
    v = s4.settled_v(row, s4.P_POINT)
    base, Gm = s4.margin_grad(row, s4.P_POINT, v[0])
    res = []
    for h in (1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 1e-5):
        J, _ = s4.jac_y(row, st, gain, h)
        F = J[0].T @ J[0] / s4.SIGMA ** 2
        cov = np.linalg.pinv(F, rcond=1e-15)
        res.append((h, float(np.sqrt(Gm[0] @ cov @ Gm[0])), np.round(np.sqrt(np.diag(F)), 1).tolist()))
    print("teacher", t, "reported SE", round(se_rep, 4), "m_F", round(base["m_F"], 4), "n_eq", base["n_eq"], "grad", np.round(Gm[0], 3).tolist())
    for r in res:
        print("   h", r[0], "SE(m_F)", round(r[1], 4), "sqrt diag F", r[2])
