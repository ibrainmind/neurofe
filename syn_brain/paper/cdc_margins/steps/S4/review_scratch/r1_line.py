"""Reviewer scratch: is the Laplace approximation wrong (curvature) for the m_F misses? For teachers 6, 15, 26, 27
and controls 0, 1: quadratic Mahalanobis distance of the truth from the MAP (naive Fisher at the MAP) vs the actual
chi2 along the straight line MAP -> truth in log-parameter space; plus chi2 at truth vs the clean target."""
import json, numpy as np
from syn_brain.paper.cdc_margins.experiments import s4_precision as s4
d = np.load(s4.PARTS / "teachers.npz")
post = json.load(open(s4.RES / "s4_posterior.json"))["rows"]
maps = {}
for G in range(4):
    p = json.load(open(s4.PARTS / f"post_{G}.json"))
    for j, t in enumerate(p["tidx"]):
        maps[t] = np.array(p["map"][j])
gain = s4._gain(); st = s4.stims_for("RICH", s4.P_POINT)
ids = [6, 15, 26, 27, 0, 1]
M = np.array([maps[t] for t in ids]); Tr = d["teachers"][ids]
J, y0 = s4.jac_y(M, st, gain, 1e-3)
fr = np.linspace(0, 1, 6)
rows = np.concatenate([M * 0 + np.concatenate([M[:, :7] * (Tr[:, :7] / M[:, :7]) ** f, M[:, 7:]], 1) for f in fr])
y = s4.run_student(rows, st, gain).reshape(len(fr), len(ids), -1)
tgt = d["target"][ids].reshape(len(ids), -1); cln = d["y_clean"][ids].reshape(len(ids), -1)
for j, t in enumerate(ids):
    dz = np.log(Tr[j, :7] / M[j, :7])
    F = J[j].T @ J[j] / s4.SIGMA ** 2
    quad = float(dz @ F @ dz)
    chi = [float(((y[i, j] - tgt[j]) ** 2).sum() / s4.SIGMA ** 2) for i in range(len(fr))]
    lin = [float((((y0[j] + J[j] @ (f * dz)) - tgt[j]) ** 2).sum() / s4.SIGMA ** 2) for f in fr]
    misfit_truth_clean = float(((y[-1, j] - cln[j]) ** 2).sum() / s4.SIGMA ** 2)
    print(t, "z_mF", round(post[t]["map"]["m_F"]["z"], 2), "quad d2", round(quad, 1),
          "dchi2 actual along line", [round(c - chi[0], 1) for c in chi], "linearised", [round(c - lin[0], 1) for c in lin],
          "euler-vs-rk4 chi2 at truth (clean)", round(misfit_truth_clean, 1), "log dz", np.round(dz, 3).tolist())
