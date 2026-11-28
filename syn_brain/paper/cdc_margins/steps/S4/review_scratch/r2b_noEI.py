"""Reviewer scratch (S4 round-2 review): H1-type CRB at 8 s settle for RICH vs RICH without EI1000
(TMS-realisable: no selective I-channel input). Information only; no threshold."""
import json, numpy as np, dataclasses, torch, time
from syn_brain.core import node
from syn_brain.paper.cdc_margins.code import margins as mg
from syn_brain.paper.cdc_margins.experiments import s4_precision as s4
gain = s4._gain()
def run(rows, stims, settle):
    rows = np.atleast_2d(rows); N, S = rows.shape[0], len(stims)
    with torch.no_grad():
        y = node.simulate_rows(s4.th_dict(rows), np.repeat(np.arange(N), S), stims * N, settle_ms=settle, gain=gain)
    return y.numpy().reshape(N, S, -1)
def jac(row, stims, settle, h=1e-4):
    th = [row[None]]
    for i in range(7):
        for s in (1, -1):
            t = row[None].copy(); t[0, i] *= np.exp(s * h); th.append(t)
    y = run(np.concatenate(th), stims, settle).reshape(15, -1)
    return np.stack([(y[1 + 2 * i] - y[2 + 2 * i]) / (2 * h) for i in range(7)], -1)
pts = {n: np.array([mg.theta_for(m)[k] for k in s4.ALL]) for n, (m, p) in mg.STUDY_POINTS.items()}
out = {}
t0 = time.time()
for n, (m, p) in mg.STUDY_POINTS.items():
    v = float(s4.settled_v(pts[n], p)[0])
    base, G = s4.margin_grad(pts[n], p, v)
    full = s4.stims_for("RICH", p)
    noei = [s for s in full if s.name != "EI1000"]
    assert len(noei) == len(full) - 1, [s.name for s in full]
    for lab, st in (("RICH", full), ("RICH_noEI1000", noei)):
        J = jac(pts[n], st, 8000)
        cov = np.linalg.pinv(J.T @ J / s4.SIGMA ** 2, rcond=1e-15)
        r = {"m_F_rel": 100 * np.sqrt(G[0] @ cov @ G[0]) / base["m_F"],
             "m_M_rel": 100 * np.sqrt(G[1] @ cov @ G[1]) / base["m_M"],
             "m_M_abs": float(np.sqrt(G[1] @ cov @ G[1]))}
        for k, co in {"c1": {"c1": 1}, "c4": {"c4": 1}, "c1*c2": {"c1": 1, "c2": 1}, "c3*c4": {"c3": 1, "c4": 1}}.items():
            r[k] = 100 * s4.lin_se(cov, co)
        out[f"{n}_{lab}_settle8000"] = {k: round(float(x), 4) for k, x in r.items()}
        print(n, lab, out[f"{n}_{lab}_settle8000"], round(time.time() - t0), flush=True)
json.dump(out, open(s4.ROOT / "steps/S4/review_scratch/r2b_noEI.json", "w"), indent=1)
